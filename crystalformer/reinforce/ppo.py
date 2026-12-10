import jax
import jax.numpy as jnp
import os
import optax
import math
from functools import partial

import crystalformer.src.checkpoint as checkpoint
from crystalformer.src.formula import find_composition_vector
from crystalformer.src.lattice import norm_lattice


def make_ppo_loss_fn(logp_fn, eps_clip, beta=0.1, alpha=0.0, gamma=1.0, lamb_g=1.0, lamb_xyz=1.0,lamb_a=1.0, lamb_w=1.0, lamb_l=1.0):

    """
    PPO clipped objective to maximize with REINFORCE KL and entropy regularization:
    J = E[min(r * A, clip(r, 1-eps, 1+eps) * A)]
        - beta * E[r * sg(logp - pretrain_logp)]
        - alpha * E[r * sg(logp)]
        + gamma * E_buffer[logp]
    """

    def ppo_loss_fn(params, key, buffer, x, old_logp, pretrain_logp, advantages):

        logp_g, logp_w, logp_xyz, logp_a, logp_l = logp_fn(params, key, *x, False)
        logp = lamb_g*logp_g + lamb_w*logp_w + lamb_xyz *logp_xyz + lamb_a*logp_a + lamb_l*logp_l

        logp_g_buffer, logp_w_buffer, logp_xyz_buffer, logp_a_buffer, logp_l_buffer = logp_fn(params, key, *buffer, False)
        logp_buffer = lamb_g*logp_g_buffer + lamb_w*logp_w_buffer + lamb_xyz *logp_xyz_buffer + lamb_a*logp_a_buffer + lamb_l*logp_l_buffer

        kl_loss = logp - pretrain_logp

        # Finding the ratio (pi_theta / pi_theta__old)
        ratios = jnp.exp(logp - old_logp)

        # Clip only the reward advantage surrogate; keep KL and entropy penalties outside
        # with stop_gradient on kl_loss and logp so:
        # 1. clipping does not drop pretrain_logp or leak a spurious -(beta + alpha) * grad(logp),
        # 2. the KL/entropy terms give the exact REINFORCE gradients -beta * r * kl_loss * grad(logp)
        #    and -alpha * r * logp * grad(logp) without the extra -(beta + alpha) * r * grad(logp) noise term.
        surr1 = ratios * advantages
        surr2 = jax.lax.clamp(1-eps_clip, ratios, 1+eps_clip) * advantages

        # Final objective of clipped PPO with KL and entropy regularization
        ppo_loss = (
            jnp.mean(jnp.minimum(surr1, surr2))
            - beta * jnp.mean(ratios * jax.lax.stop_gradient(kl_loss))
            - alpha * jnp.mean(ratios * jax.lax.stop_gradient(logp))
            + gamma * jnp.mean(logp_buffer)
        )

        return ppo_loss, (jnp.mean(kl_loss), -jnp.mean(logp_g), -jnp.mean(logp_w), -jnp.mean(logp_a), -jnp.mean(logp_xyz), -jnp.mean(logp_l))
    
    return ppo_loss_fn


def update_replay_buffer(exp_buffer, G, L, XYZ, A, W, rewards, batchsize):
    """Update experience replay buffer with top-k samples based on rewards."""
    # Concatenate current batch with buffer for each component
    G_combined = jnp.concatenate([exp_buffer[0], G], axis=0)
    L_combined = jnp.concatenate([exp_buffer[1], L], axis=0)
    XYZ_combined = jnp.concatenate([exp_buffer[2], XYZ], axis=0)
    A_combined = jnp.concatenate([exp_buffer[3], A], axis=0)
    W_combined = jnp.concatenate([exp_buffer[4], W], axis=0)
    rewards_combined = jnp.concatenate([exp_buffer[5], rewards], axis=0)

    # Keep top-k samples (descending sort by reward)
    buffersize = batchsize // 10
    topk_idx = jnp.argsort(-rewards_combined)[:buffersize]

    return (
        G_combined[topk_idx],
        L_combined[topk_idx],
        XYZ_combined[topk_idx],
        A_combined[topk_idx],
        W_combined[topk_idx],
        rewards_combined[topk_idx]
    )


def train(key, optimizer, opt_state, logp_fn, batch_reward_fn, ppo_loss_fn, sample_crystal, composition, params, epoch_finished, epochs, ppo_epochs, batchsize, path):

    is_comp_provided = jnp.sum(composition) > 0
    num_devices = jax.local_device_count()
    batch_per_device = batchsize // num_devices
    shape_prefix = (num_devices, batch_per_device)
    print("num_devices: ", num_devices)
    print("batchsize: ", batchsize)
    print("batch_per_device: ", batch_per_device)
    print("shape_prefix: ", shape_prefix)
    print("is_comp_provided: ", is_comp_provided)

    @partial(jax.pmap, axis_name="p", in_axes=(None, None, None, None, 0, 0, 0, 0), out_axes=(None, None, 0),)
    def step(params, key, opt_state, buffer, x, old_logp, pretrain_logp, advantages):
        value, grad = jax.value_and_grad(ppo_loss_fn, has_aux=True)(params, key, buffer, x, old_logp, pretrain_logp, advantages)
        grad = jax.lax.pmean(grad, axis_name="p")
        value = jax.lax.pmean(value, axis_name="p")
        grad = jax.tree_util.tree_map(lambda g_: g_ * -1.0, grad)  # invert gradient for maximization
        updates, opt_state = optimizer.update(grad, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, value

    log_filename = os.path.join(path, "data.txt")
    f = open(log_filename, "w" if epoch_finished == 0 else "a", buffering=1, newline="\n")
    if os.path.getsize(log_filename) == 0:
        if is_comp_provided:
            f.write("epoch e_mean e_err e_max e_min attempt unique_space_groups unique_wyckoff_sequences unique_atom_sequences unique_WA_combinations kl g w a xyz l\n")
        else:
            f.write("epoch f_mean f_err f_max\n")

    pretrain_params = params
    logp_fn = jax.jit(logp_fn, static_argnums=8)
    
    global_ehull_min = jnp.inf
    for epoch in range(epoch_finished+1, epoch_finished+epochs+1):

        # Accumulate samples until we have batchsize that match the formula
        accumulated_G = []
        accumulated_XYZ = []
        accumulated_A = []
        accumulated_W = []
        accumulated_M = []
        accumulated_L = []
        
        num_matched = 0
        max_attempts = 1000
        attempt = 0
        
        while num_matched < batchsize and attempt < max_attempts:
            key, subkey = jax.random.split(key)

            sample_bs = 10 * batchsize if is_comp_provided else batchsize
            G, XYZ, A, W, M, L = sample_crystal(subkey, params, sample_bs, composition)

            if is_comp_provided:
                actual_compositions = jax.vmap(find_composition_vector)(A, M)
                formula_match = jnp.all(actual_compositions == composition, axis=1)
            else:
                formula_match = jnp.ones(G.shape[0], dtype=bool)
            
            # Get number of matched samples
            num_new_matched = int(jnp.sum(formula_match))
            
            if num_new_matched > 0:
                # Calculate how many we still need
                remaining = batchsize - num_matched
                to_take = min(num_new_matched, remaining)
                
                # Extract matched samples using boolean indexing
                G_matched = G[formula_match]
                XYZ_matched = XYZ[formula_match]
                A_matched = A[formula_match]
                W_matched = W[formula_match]
                M_matched = M[formula_match]
                L_matched = L[formula_match]
                
                # Take only the number we need
                accumulated_G.append(G_matched[:to_take])
                accumulated_XYZ.append(XYZ_matched[:to_take])
                accumulated_A.append(A_matched[:to_take])
                accumulated_W.append(W_matched[:to_take])
                accumulated_M.append(M_matched[:to_take])
                accumulated_L.append(L_matched[:to_take])
                
                num_matched += to_take
                print (f'collected {num_matched} samples with {attempt+1} attempts') 

            attempt += 1
        
        if num_matched < batchsize:
            raise RuntimeError(f"Epoch {epoch} - Could only generate {num_matched} formula-matching crystals after {max_attempts} attempts, but needed {batchsize}. Stopping training.")
        
        # Concatenate all accumulated samples
        G = jnp.concatenate(accumulated_G, axis=0)
        XYZ = jnp.concatenate(accumulated_XYZ, axis=0)
        A = jnp.concatenate(accumulated_A, axis=0)
        W = jnp.concatenate(accumulated_W, axis=0)
        M = jnp.concatenate(accumulated_M, axis=0)
        L = jnp.concatenate(accumulated_L, axis=0)
        
        # Truncate to exactly batchsize (should already be exact, but just in case)
        G = G[:batchsize]
        XYZ = XYZ[:batchsize]
        A = A[:batchsize]
        W = W[:batchsize]
        M = M[:batchsize]
        L = L[:batchsize]

        print (f'sampling done, move on to ppo') 
        
        if is_comp_provided:
            # Compute unique number of space groups 
            unique_space_groups = jnp.unique(G, return_counts=False).shape[0]
            # Number of unique wyckoff sequences for those matched formula
            unique_wyckoff_sequences = jnp.unique(W, axis=0, return_counts=False).shape[0]
            unique_atom_sequences = jnp.unique(A, axis=0, return_counts=False).shape[0]
            # Number of unique (W, A) combinations
            WA_combined = jnp.concatenate([W, A], axis=1)
            unique_WA_combinations = jnp.unique(WA_combined, axis=0, return_counts=False).shape[0]

        x = (G, L, XYZ, A, W)

        if is_comp_provided:
            # only using this type of reward when composition is provided
            ehull = batch_reward_fn(x, path, epoch)

            ehull_min = jnp.min(ehull)
            ehull_max = jnp.max(ehull)
            ehull_mean = jnp.mean(ehull)
            ehull_err = jnp.std(ehull)/jnp.sqrt(batchsize)

            global_ehull_min = jnp.minimum(global_ehull_min, ehull_min)
            rewards = global_ehull_min - ehull
        else:
            rewards = - batch_reward_fn(x)
            f_mean = jnp.mean(rewards)
            f_err = jnp.std(rewards) / jnp.sqrt(batchsize)

        baseline = rewards.mean() if epoch == epoch_finished+1 else 0.95 * baseline + 0.05 * rewards.mean()
        advantages = rewards - baseline

        G, L, XYZ, A, W = x
        L = norm_lattice(G, W, L)
        x = (G, L, XYZ, A, W)
        # add composition information
        x = (composition[None, :].repeat(x[0].shape[0], axis=0),) + x
        
        if epoch == epoch_finished+1:
            exp_buffer = (
                jnp.empty_like(G[:0]),     # G
                jnp.empty_like(L[:0]),     # L
                jnp.empty_like(XYZ[:0]),   # XYZ
                jnp.empty_like(A[:0]),     # A
                jnp.empty_like(W[:0]),     # W
                jnp.empty((0,))            # rewards
            )

        exp_buffer = update_replay_buffer(exp_buffer, G, L, XYZ, A, W, rewards, batchsize)
        buffer = exp_buffer[:5]
        # add composition information
        buffer = (composition[None, :].repeat(buffer[0].shape[0], axis=0),) + buffer

        key, subkey1, subkey2 = jax.random.split(key, 3)
        logp_g, logp_w, logp_xyz, logp_a, logp_l = logp_fn(params, subkey1, *x, False)
        old_logp = logp_g + logp_w + logp_xyz + logp_a + logp_l

        logp_g, logp_w, logp_xyz, logp_a, logp_l = logp_fn(pretrain_params, subkey2, *x, False)
        pretrain_logp = logp_g + logp_w + logp_xyz + logp_a + logp_l

        x = jax.tree_util.tree_map(lambda _x: _x.reshape(shape_prefix + _x.shape[1:]), x)
        old_logp = old_logp.reshape(shape_prefix + old_logp.shape[1:])
        pretrain_logp = pretrain_logp.reshape(shape_prefix + pretrain_logp.shape[1:])
        advantages = advantages.reshape(shape_prefix + advantages.shape[1:])

        for _ in range(ppo_epochs):
            key, subkey = jax.random.split(key)
            params, opt_state, value = step(params, subkey, opt_state, buffer, x, old_logp, pretrain_logp, advantages)
            ppo_loss, (kl_loss, entropy_g, entropy_w, entropy_a, entropy_xyz, entropy_l) = value
        
        if is_comp_provided:
            f.write( ("%6d" + 4*"  %.6f" + 5*"  %3d" + 6*"  %.6f"+ "\n") % (epoch, ehull_mean, ehull_err, ehull_max, ehull_min, attempt, unique_space_groups, unique_wyckoff_sequences, unique_atom_sequences, unique_WA_combinations, 
                kl_loss[0], entropy_g[0], entropy_w[0], entropy_a[0], entropy_xyz[0], entropy_l[0]))
        else:
            f.write( ("%6d" + 3*"  %.6f" +"\n") % (epoch, f_mean, f_err, jnp.max(rewards)) )

        if epoch % 10 == 0:
            ckpt = {"params": params,
                    "opt_state" : opt_state
                   }
            ckpt_filename = os.path.join(path, "epoch_%06d.pkl" %(epoch))
            checkpoint.save_data(ckpt, ckpt_filename)
            print("Save checkpoint file: %s" % ckpt_filename)

    f.close()

    return params, opt_state
