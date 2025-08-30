from gplearn.genetic import SymbolicRegressor
from gplearn.functions import make_function
import time
import os
import pickle
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from .dataset import synthetic_dataset
import numpy as np

def save_checkpoint(model, checkpoint_path, extra_info=None):
    """Save model checkpoint with additional info"""
    checkpoint_data = {
        'model': model,
        'save_time': time.time(),
        'extra_info': extra_info or {}
    }
    
    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint_data, f)
    
    print(f"Model checkpoint saved to: {checkpoint_path}")
    if hasattr(model, '_program') and model._program:
        print(f"Current best equation: {model._program}")
        print(f"Current fitness: {model._program.raw_fitness_:.6f}")

def load_checkpoint(checkpoint_path):
    """Load model checkpoint"""
    try:
        with open(checkpoint_path, 'rb') as f:
            checkpoint_data = pickle.load(f)
        
        print(f"Model checkpoint loaded from: {checkpoint_path}")
        model = checkpoint_data['model']
        
        if hasattr(model, '_program') and model._program:
            print(f"Loaded equation: {model._program}")
            print(f"Loaded fitness: {model._program.raw_fitness_:.6f}")
            print(f"Current generations: {model.generations}")
        
        return model, checkpoint_data.get('extra_info', {})
    
    except FileNotFoundError:
        print(f"Checkpoint file not found: {checkpoint_path}")
        return None, {}
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return None, {}

def run_gplearn(X_train, y_train, X_test, y_test, gt_equation="", var_order=None, log_file_path="gplearn_res",
                population_size=495, generations=5500, # equivalent to 10 iterations in lasr
                tournament_size=25, verbose=1, 
                checkpoint_path=None, continue_training=False, additional_generations=None):

    def _exp(x):
        x = np.asarray(x, dtype=np.float64)
        result = np.ones_like(x)
        safe_mask = (x > -100) & (x < 100)
        result[safe_mask] = np.exp(x[safe_mask])
        result[x >= 100] = 1e10
        result[x <= -100] = 1e-10
        return np.clip(result, -1e10, 1e10)
    
    exp_func = make_function(function=_exp, name='exp', arity=1)

    function_set = ['add', 'sub', 'mul', 'div', 'neg', 'inv', exp_func]  # for eq8
    
    if continue_training and checkpoint_path and os.path.exists(checkpoint_path):
        print("Loading existing model for continued training...")
        est_gp, extra_info = load_checkpoint(checkpoint_path)
        
        if est_gp is not None:
            if additional_generations:
                new_total_generations = est_gp.generations + additional_generations
                print(f"Continuing training from {est_gp.generations} to {new_total_generations} generations")
                est_gp.generations = new_total_generations
            else:
                print(f"Continuing training with current generation setting: {est_gp.generations}")
        else:
            print("Failed to load checkpoint, starting new training...")
            continue_training = False
    
    # create new model if not continuing
    if not continue_training:
        print("Starting new training...")
        est_gp = SymbolicRegressor(
            population_size=population_size,
            generations=generations,
            tournament_size=tournament_size,
            stopping_criteria=4e-7,
            const_range=(-10, 10),
            n_jobs=-1,
            p_crossover=0.7,
            p_subtree_mutation=0.1,
            p_hoist_mutation=0.05,
            p_point_mutation=0.1,
            max_samples=0.9,
            verbose=verbose,
            parsimony_coefficient=0.001,
            function_set=function_set,
            metric='mse',
            random_state=1224,
            warm_start=True 
        )
    
    # train the model
    start_time = time.time()
    try:
        est_gp.fit(X_train, y_train)
        print("Training completed successfully")
        
        # save checkpoint after successful training
        if checkpoint_path:
            extra_info = {
                'training_completed': True,
                'final_generations': est_gp.generations
            }
            save_checkpoint(est_gp, checkpoint_path, extra_info)
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        # save checkpoint on interruption
        if checkpoint_path:
            extra_info = {
                'training_interrupted': True,
                'interrupted_at_generation': len(est_gp.run_details_['generation']) if hasattr(est_gp, 'run_details_') else 'unknown'
            }
            save_checkpoint(est_gp, checkpoint_path, extra_info)
        raise
    except Exception as e:
        print(f"Training failed with error: {e}")
        # save checkpoint even on error
        if checkpoint_path:
            extra_info = {
                'training_failed': True,
                'error_message': str(e)
            }
            save_checkpoint(est_gp, checkpoint_path, extra_info)
        raise
    
    runtime = time.time() - start_time
    
    # eval the model
    y_pred = est_gp.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    complexity = est_gp._program.length_
    
    return {
        'method': 'gplearn',
        'equation': str(est_gp._program),
        'r2_score': r2,
        'mse': mse,
        'mae': mae,
        'runtime': runtime,
        'complexity': complexity,
        'model': est_gp,
        'gt_equation': gt_equation,
        'var_order': var_order,
        'y_test': y_test,
        'y_pred': y_pred
    }

def output_res(idx, result, summary_fp):
    gt_eq = result.get('gt_equation', 'Unknown')
    pred_eq = str(result['equation'])
    mse = result['mse']
    mae = result['mae']
    r2 = result['r2_score']
    complexity = result['complexity']
    runtime = result['runtime']
    var_order = result.get('var_order', {})
    
    # replace variable names in pred
    if var_order:
        for x in reversed(list(var_order.keys())):
            pred_eq = pred_eq.replace(x, var_order[x])
        if ' = ' in gt_eq:
            left_side = gt_eq.split(" = ")[0]
            pred_eq = left_side + " = " + pred_eq

    print("-" * 20, file=summary_fp)
    print(f"GT Equation #{idx}: {gt_eq}", file=summary_fp)
    print(f"Pred Equation #{idx}: {pred_eq}", file=summary_fp)
    print(f"Loss: {mse:.6f}, Complexity: {complexity}", file=summary_fp)
    print("", file=summary_fp)
    print(f"Additional Metrics:", file=summary_fp)
    print(f"  R2 Score: {r2:.6f}", file=summary_fp)
    print(f"  MSE: {mse:.6f}", file=summary_fp)
    print(f"  MAE: {mae:.6f}", file=summary_fp)
    print(f"  Runtime: {runtime:.2f} seconds", file=summary_fp)
    print("-" * 20, file=summary_fp)
    print("\n", file=summary_fp)

def eval_checkpoint(checkpoint_path, X_test, y_test):
    """Evaluate a saved checkpoint without full training"""
    model, _ = load_checkpoint(checkpoint_path)
    
    if model is None:
        print("No valid checkpoint found for evaluation")
        return None
    
    print("\n" + "="*50)
    print("CHECKPOINT EVALUATION")
    print("="*50)
    
    if hasattr(model, '_program') and model._program:
        print(f"Current equation: {model._program}")
        print(f"Training fitness: {model._program.raw_fitness_:.6f}")
        
        # eval on test data
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        print(f"Test R2 Score: {r2:.6f}")
        print(f"Test MSE: {mse:.6f}")
        print(f"Test MAE: {mae:.6f}")
        print(f"Program Complexity: {model._program.length_}")
        
        if hasattr(model, 'run_details_'):
            completed_gens = len(model.run_details_['generation'])
            print(f"Completed Generations: {completed_gens}")
        
        print("="*50)
        
        return {
            'equation': str(model._program),
            'training_fitness': model._program.raw_fitness_,
            'test_r2': r2,
            'test_mse': mse,
            'test_mae': mae,
            'complexity': model._program.length_
        }
    else:
        print("No valid program found in checkpoint")
        return None

# execution parameters
equations_to_keep = {8}
num_samples = 2000
noise = 0.0001

# training parameters
CONTINUE_TRAINING = False  # continue from checkpoint
ADDITIONAL_GENERATIONS = 11000  # additional generations if continuing
JUST_EVALUATE = True # evaluate existing checkpoint

# create output directory
log_file_path = "gplearn_res"
if not os.path.exists(log_file_path):
    os.makedirs(log_file_path)

checkpoint_dir = os.path.join(log_file_path, "checkpoints")
if not os.path.exists(checkpoint_dir):
    os.makedirs(checkpoint_dir)

dataset, hints = synthetic_dataset(
    num_samples=num_samples,
    noise=noise,
    equations_to_keep=equations_to_keep,
    use_hints=False
)

for idx, (equation_str, (X, Y, var_order)) in dataset:
    print(f"\nProcessing Equation {idx}: {equation_str[:50]}...")
    
    checkpoint_path = os.path.join(checkpoint_dir, f"equation_{idx}_checkpoint.pkl")
    
    split_idx = int(0.8 * len(Y))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = Y[:split_idx], Y[split_idx:]
    
    # just evaluate existing checkpoint
    if JUST_EVALUATE:
        print("Evaluating existing checkpoint...")
        eval_result = eval_checkpoint(checkpoint_path, X_test, y_test)
        continue
    
    # continue training or start new
    try:
        result = run_gplearn(
            X_train, y_train, X_test, y_test, 
            gt_equation=equation_str,
            var_order=var_order,
            log_file_path=log_file_path,
            checkpoint_path=checkpoint_path,
            continue_training=CONTINUE_TRAINING,
            additional_generations=ADDITIONAL_GENERATIONS if CONTINUE_TRAINING else None
        )
        
        # save results to summary file
        summary_path = os.path.join(log_file_path, f"summary_eq_{idx}.txt")
        with open(summary_path, "w") as summary_fp:
            output_res(idx, result, summary_fp)
        
    except Exception as e:
        print(f"Error processing equation {idx}: {e}")
        import traceback
        traceback.print_exc()
        continue
