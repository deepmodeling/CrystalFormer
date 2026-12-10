import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax.flatten_util import ravel_pytree
from functools import partial
import os
import optax
import warnings
warnings.filterwarnings("ignore")

from crystalformer.src.loss import make_loss_fn
from crystalformer.src.transformer import make_transformer
from crystalformer.src.sample import make_sample_crystal
from crystalformer.src.formula import formula_string_to_composition_vector
import crystalformer.src.checkpoint as checkpoint
from crystalformer.reinforce.ppo import train, make_ppo_loss_fn, load_ppo_checkpoints

from orb_models.forcefield import pretrained

def main():
    import argparse
    parser = argparse.ArgumentParser(description='')

    group = parser.add_argument_group('training parameters')
    group.add_argument('--epochs', type=int, default=100, help='')
    group.add_argument('--batchsize', type=int, default=100, help='')
    group.add_argument('--lr', type=float, default=1e-5, help='learning rate')
    group.add_argument('--lr_decay', type=float, default=0.0, help='lr decay')
    group.add_argument('--weight_decay', type=float, default=0.0, help='weight decay')
    group.add_argument('--clip_grad', type=float, default=1.0, help='clip gradient')
    group.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw"], help="optimizer type")

    group.add_argument("--folder", default="./data/", help="the folder to save data")
    group.add_argument("--restore_path", default=None, help="checkpoint path or file to resume policy/optimizer state from")
    group.add_argument("--pretrain_path", default=None, help="pretrained reference checkpoint path or file for frozen KL regularization (defaults to --restore_path when omitted)")

    group.add_argument('--num_io_process', type=int, default=40, help='number of process used in multiprocessing io')

    group = parser.add_argument_group('transformer parameters')
    group.add_argument('--Nf', type=int, default=5, help='number of frequencies for fc')
    group.add_argument('--Kx', type=int, default=16, help='number of modes in x')
    group.add_argument('--Kl', type=int, default=4, help='number of modes in lattice')
    group.add_argument('--h0_size', type=int, default=256, help='hidden layer dimension for the first atom, 0 means we simply use a table for first aw_logit')
    group.add_argument('--transformer_layers', type=int, default=16, help='The number of layers in transformer')
    group.add_argument('--num_heads', type=int, default=8, help='The number of heads')
    group.add_argument('--key_size', type=int, default=32, help='The key size')
    group.add_argument('--model_size', type=int, default=256, help='The model size')
    group.add_argument('--embed_size', type=int, default=256, help='The enbedding size')
    group.add_argument('--dropout_rate', type=float, default=0.1, help='The dropout rate for MLP')
    group.add_argument('--attn_dropout', type=float, default=0.1, help='The dropout rate for attention')

    group = parser.add_argument_group('physics parameters')
    group.add_argument('--n_max', type=int, default=21, help='The maximum number of atoms in the cell')
    group.add_argument('--atom_types', type=int, default=119, help='Atom types including the padded atoms')
    group.add_argument('--wyck_types', type=int, default=28, help='Number of possible multiplicites including 0')

    group = parser.add_argument_group('sampling parameters')
    group.add_argument('--formula', type=str, default=None, help='chemical formula of the compound')
    group.add_argument('--K', type=int, default=0, help='top K number of space groups. 0 means we sample spacegroup')
    group.add_argument('--spacegroup', type=int, default=None, help='the spacegroup number 1-230')
    group.add_argument('--top_p', type=float, default=1.0, help='1.0 means un-modified logits, smaller value of p give give less diverse samples')
    group.add_argument('--temperature', type=float, default=1.0, help='temperature used for sampling')

    group = parser.add_argument_group('reinforcement learning parameters')
    group.add_argument('--reward', type=str, default='ehull', choices=['ehull', 'prop', 'dielectric', 'density'], help='reward function to use')
    group.add_argument('--relaxation', action='store_true', help='whether to relax the structures')
    group.add_argument('--convex_path', type=str, default='/home/user_wanglei/private/datafile/crystalgpt/checkpoint/alex20/convex_hull_pbe.json.bz2')
    group.add_argument('--alpha', type=float, default=0.1, help='weight for entropy regulalization')
    group.add_argument('--beta', type=float, default=0.1, help='weight for KL divergence')
    group.add_argument('--gamma', type=float, default=1.0, help='weight for experience buffer')
    group.add_argument('--eps_clip', type=float, default=0.2, help='clip parameter for PPO')
    group.add_argument('--ehull_clip', type=float, default=20, help='clip parameter for ehull value')
    group.add_argument('--ppo_epochs', type=int, default=5, help='number of PPO epochs')
    group.add_argument('--mlff_model', type=str, default='orb-v3-conservative-inf-mpa', choices=['orb-v2', 'orb-v3-conservative-inf-mpa', 'orb-v3-direct-20-mpa', 'matgl'], help='the model to use for RL reward')
    group.add_argument('--mlff_path', type=str, default='/home/user_wanglei/private/datafile/crystalgpt/checkpoint/alex20/orb-v3-conservative-inf-mpa-20250404.ckpt', help='path to the MLFF model')

    group = parser.add_argument_group('loss parameters')
    group.add_argument("--lamb_a", type=float, default=1.0, help="weight for the a part")
    group.add_argument("--lamb_g", type=float, default=1.0, help="weight for the g partc")
    group.add_argument("--lamb_xyz", type=float, default=1.0, help="weight for the xyz part")
    group.add_argument("--lamb_w", type=float, default=1.0, help="weight for the w part")
    group.add_argument("--lamb_l", type=float, default=1.0, help="weight for the lattice part")

    group = parser.add_argument_group('property reward parameters')
    group.add_argument('--target', type=float, default=-3, help='target property value to optimize')
    group.add_argument('--dummy_value', type=float, default=0, help='dummy value for the property')
    group.add_argument('--loss_type', type=str, default='mse', choices=['mse', 'mae'], help='loss type for the property reward')

    args = parser.parse_args()
    
    print("================ parameters ================")
    # print all the parameters
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")


    print("\n========== Prepare transformer ==========")
    ################### Model #############################
    key = jax.random.PRNGKey(42)
    params, transformer = make_transformer(key, args.Nf, args.Kx, args.Kl, args.n_max, 
                                        args.h0_size, 
                                        args.transformer_layers, args.num_heads, 
                                        args.key_size, args.model_size, args.embed_size, 
                                        args.atom_types, args.wyck_types,
                                        args.dropout_rate, args.attn_dropout)

    transformer_name = 'Nf_%d_Kx_%d_Kl_%d_h0_%d_l_%d_H_%d_k_%d_m_%d_e_%d_drop_%g'%(args.Nf, args.Kx, args.Kl, args.h0_size, args.transformer_layers, args.num_heads, args.key_size, args.model_size, args.embed_size, args.dropout_rate)

    print ("# of transformer params", ravel_pytree(params)[0].size) 

    if args.formula is not None:
        composition = formula_string_to_composition_vector(args.formula)
    else:
        composition = jnp.zeros((args.atom_types,), dtype=int)
    print ('composition vector of', args.formula)
    print (composition)

    ################### Train #############################

    loss_fn, logp_fn = make_loss_fn(args.n_max, args.atom_types, args.wyck_types, args.Kx, args.Kl, transformer)

    print("\n========== Prepare logs ==========")

    if args.optimizer != "none" or args.restore_path is None:
        output_path = args.folder + "%s_%s_ppo_%d_a_%g_b_%g_c_%g_T_%g_" % (args.formula, args.mlff_model, args.ppo_epochs, args.alpha, args.beta, args.gamma, args.temperature) \
                    + ("spg_%d_" %args.spacegroup if args.spacegroup is not None else "K_%d_"%args.K) \
                    + ("relax_" if args.relaxation else "") \
                    + ("eclip_%g_"%(args.ehull_clip) ) \
                    + ('g_%g_w_%g_a_%g_xyz_%g_l_%g_'%(args.lamb_g, args.lamb_w, args.lamb_a, args.lamb_xyz, args.lamb_l)) \
                    + args.optimizer+"_bs_%d_lr_%g" % (args.batchsize, args.lr) \
                    + ("_wd_%g"%(args.weight_decay) if args.optimizer == "adamw" else "") \
                    +  "_" + transformer_name 

        os.makedirs(output_path, exist_ok=True)
        print("Create directory for output: %s" % output_path)
    else:
        output_path = os.path.dirname(args.restore_path)
        print("Will output samples to: %s" % output_path)


    schedule = lambda t: args.lr/(1+args.lr_decay*t)

    if args.optimizer == "adam":
        optimizer = optax.chain(optax.clip_by_global_norm(args.clip_grad), 
                                optax.scale_by_adam(), 
                                optax.scale_by_schedule(schedule), 
                                optax.scale(-1.))
    elif args.optimizer == 'adamw':
        optimizer = optax.chain(optax.clip(args.clip_grad),
                                optax.adamw(learning_rate=schedule, weight_decay=args.weight_decay)
                            )

    opt_state = optimizer.init(params)

    print("\n========== Load checkpoint==========")
    params, pretrain_params, opt_state, epoch_finished = load_ppo_checkpoints(
        params,
        opt_state,
        restore_path=args.restore_path,
        output_path=output_path,
        pretrain_path=args.pretrain_path,
    )

    print("\n========== Load mlff ==========")
    print(f"Using {args.mlff_model} model at {args.mlff_path}")
    if args.mlff_model in pretrained.ORB_PRETRAINED_MODELS:
        from orb_models.forcefield.calculator import ORBCalculator
        orbff = pretrained.ORB_PRETRAINED_MODELS[args.mlff_model](args.mlff_path, device='cuda')
        calc = ORBCalculator(orbff, device='cuda')
    
    elif args.mlff_model == "matgl":
        # only available for property reward
        import matgl
        # try split the mlff_path according to the ',' symbol
        if ',' in args.mlff_path:
            import torch
            torch.set_default_dtype(torch.float32)
            model1 = matgl.load_model(args.mlff_path.split(',')[0])
            model1 = model1.predict_structure
            model2 = matgl.load_model(args.mlff_path.split(',')[1])
            model2 = partial(model2.predict_structure, state_attr=torch.tensor([0]))
            model = [model1, model2]
            
        else:
            model = matgl.load_model(args.mlff_path)
            model = model.predict_structure

    else:
        raise NotImplementedError

    print("\n========== Load rl reward ==========")

    if args.reward == "force":
        from crystalformer.reinforce.reward import make_force_reward_fn
        _, batch_reward_fn = make_force_reward_fn(calc)

    elif args.reward == "ehull":
        import json, bz2
        from crystalformer.reinforce.reward import make_ehull_reward_fn
        with bz2.open(args.convex_path) as fh:
            ref_data = json.loads(fh.read().decode('utf-8'))
            # remove 'structure' key in the 'entries' dictionary to reduce the size of the ref_data
            for entry in ref_data['entries']:
                entry.pop('structure')
                
        _, batch_reward_fn = make_ehull_reward_fn(calc, ref_data, n_jobs=args.num_io_process, 
                                                  relaxation=args.relaxation, clip_value=args.ehull_clip)
    
    elif args.reward == "prop":
        from crystalformer.reinforce.reward import make_prop_reward_fn
        _, batch_reward_fn = make_prop_reward_fn(model, args.target, args.dummy_value, args.loss_type)

    elif args.reward == "dielectric":
        assert len(model) == 2, "Two models are required for dielectric reward"
        from crystalformer.reinforce.reward import make_dielectric_reward_fn
        _, batch_reward_fn = make_dielectric_reward_fn(model, args.dummy_value)

    elif args.reward == "density":
        from crystalformer.reinforce.reward import make_density_reward_fn
        _, batch_reward_fn = make_density_reward_fn(inverse=False)

    else:
        raise NotImplementedError

    print("\n========== Load sample function ==========")

    sample_crystal = make_sample_crystal(transformer, args.n_max, args.atom_types, args.wyck_types, args.Kx, args.Kl, None, args.top_p, args.temperature, K=args.K, g=args.spacegroup)

    print("\n========== Start RL training ==========")
    ppo_loss_fn = make_ppo_loss_fn(logp_fn, args.eps_clip, beta=args.beta, alpha=args.alpha, gamma=args.gamma,
                                   lamb_g = args.lamb_g, lamb_a = args.lamb_a, lamb_w = args.lamb_w, lamb_xyz = args.lamb_xyz, lamb_l = args.lamb_l
                                   )

    # PPO training
    params, opt_state = train(key, optimizer, opt_state, logp_fn, batch_reward_fn, ppo_loss_fn, sample_crystal,
                               composition, params, epoch_finished, args.epochs, args.ppo_epochs, args.batchsize, output_path,
                               pretrain_params=pretrain_params
                               )


if __name__ == "__main__":
    main()
