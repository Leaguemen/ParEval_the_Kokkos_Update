import json

def filter_kokkos_serial_prompts():
    """Filter generation-prompts.json to get only Kokkos and serial prompts"""
    
    # Load the generation prompts
    try:
        with open('prompts/generation-prompts.json', 'r') as f:
            all_prompts = json.load(f)
    except FileNotFoundError:
        print("Error: generation-prompts.json not found in prompts/ directory")
        return
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in generation-prompts.json: {e}")
        return
    
    # Filter for Kokkos and serial prompts
    filtered_prompts = [
        prompt for prompt in all_prompts 
        if prompt.get('parallelism_model') in ['kokkos', 'serial']
    ]
    
    # Save filtered prompts
    output_file = 'kokkos-serial-prompts.json'
    with open(output_file, 'w') as f:
        json.dump(filtered_prompts, f, indent=2)
    
    # Print statistics
    print(f"=== FILTERING RESULTS ===")
    print(f"Total prompts in original file: {len(all_prompts)}")
    print(f"Kokkos and serial prompts: {len(filtered_prompts)}")
    print(f"Saved to: {output_file}")
    
    # Count by parallelism model
    kokkos_count = len([p for p in filtered_prompts if p['parallelism_model'] == 'kokkos'])
    serial_count = len([p for p in filtered_prompts if p['parallelism_model'] == 'serial'])
    
    print(f"\nBreakdown:")
    print(f"  Kokkos prompts: {kokkos_count}")
    print(f"  Serial prompts: {serial_count}")
    
    # Count by problem type
    problem_types = {}
    for prompt in filtered_prompts:
        ptype = prompt.get('problem_type', 'unknown')
        problem_types[ptype] = problem_types.get(ptype, 0) + 1
    
    print(f"\nProblem types covered:")
    for ptype, count in sorted(problem_types.items()):
        print(f"  {ptype}: {count}")
    
    # Show unique problems
    unique_problems = set()
    for prompt in filtered_prompts:
        unique_problems.add(prompt.get('name', 'unknown'))
    
    print(f"\nUnique problems: {len(unique_problems)}")
    
    return filtered_prompts

def filter_by_specific_models(models=['kokkos', 'serial']):
    """Filter prompts by specific parallelism models"""
    
    with open('prompts/generation-prompts.json', 'r') as f:
        all_prompts = json.load(f)
    
    filtered_prompts = [
        prompt for prompt in all_prompts 
        if prompt.get('parallelism_model') in models
    ]
    
    # Create filename based on models
    model_names = '-'.join(models)
    output_file = f'{model_names}-prompts.json'
    
    with open(output_file, 'w') as f:
        json.dump(filtered_prompts, f, indent=2)
    
    print(f"Filtered {len(filtered_prompts)} prompts for models {models}")
    print(f"Saved to: {output_file}")
    
    return filtered_prompts

def show_available_models():
    """Show all available parallelism models in the dataset"""
    
    with open('prompts/generation-prompts.json', 'r') as f:
        all_prompts = json.load(f)
    
    models = set()
    for prompt in all_prompts:
        models.add(prompt.get('parallelism_model', 'unknown'))
    
    print("Available parallelism models:")
    for model in sorted(models):
        count = len([p for p in all_prompts if p.get('parallelism_model') == model])
        print(f"  {model}: {count} prompts")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--show-models':
            show_available_models()
        elif sys.argv[1] == '--custom':
            # Allow custom model selection
            models = sys.argv[2:] if len(sys.argv) > 2 else ['kokkos', 'serial']
            filter_by_specific_models(models)
        else:
            print("Usage:")
            print("  python filter_kokkos_serial.py                    # Filter Kokkos and serial")
            print("  python filter_kokkos_serial.py --show-models      # Show available models")
            print("  python filter_kokkos_serial.py --custom omp cuda  # Filter custom models")
    else:
        # Default: filter Kokkos and serial
        filter_kokkos_serial_prompts()