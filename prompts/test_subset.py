import json

def load_json_file(filepath):
    """Load and parse a JSON file"""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: File {filepath} not found")
        return None
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in {filepath}: {e}")
        return None

def prompt_to_key(prompt_obj):
    """Convert a prompt object to a unique key for comparison"""
    return (
        prompt_obj.get('name', ''),
        prompt_obj.get('parallelism_model', ''),
        prompt_obj.get('problem_type', '')
    )

def normalize_prompt(prompt_obj):
    """Normalize prompt object for comparison (remove whitespace differences)"""
    normalized = prompt_obj.copy()
    if 'prompt' in normalized:
        # Normalize whitespace in prompt text
        normalized['prompt'] = ' '.join(normalized['prompt'].split())
    return normalized

def test_subset_relationship():
    """Test if generate-prompts-mpi-serial.json is a subset of generation-prompts.json"""
    
    # Load both files
    print("Loading JSON files...")
    subset_data = load_json_file('prompts/generate-prompts-mpi-serial.json')
    superset_data = load_json_file('prompts/generation-prompts.json')
    
    if subset_data is None or superset_data is None:
        return False
    
    print(f"Loaded {len(subset_data)} prompts from generate-prompts-mpi-serial.json")
    print(f"Loaded {len(superset_data)} prompts from generation-prompts.json")
    
    # Create dictionaries for fast lookup
    superset_dict = {}
    for prompt in superset_data:
        key = prompt_to_key(prompt)
        superset_dict[key] = normalize_prompt(prompt)
    
    # Check if each prompt in subset exists in superset
    missing_prompts = []
    different_prompts = []
    found_count = 0
    
    for subset_prompt in subset_data:
        subset_key = prompt_to_key(subset_prompt)
        normalized_subset = normalize_prompt(subset_prompt)
        
        if subset_key in superset_dict:
            found_count += 1
            # Check if the prompts are identical
            superset_prompt = superset_dict[subset_key]
            
            # Compare all fields except prompt text (which we normalize)
            subset_copy = normalized_subset.copy()
            superset_copy = superset_prompt.copy()
            
            if subset_copy != superset_copy:
                different_prompts.append({
                    'key': subset_key,
                    'differences': find_differences(subset_copy, superset_copy)
                })
        else:
            missing_prompts.append(subset_key)
    
    # Print results
    print(f"\n=== SUBSET TEST RESULTS ===")
    print(f"Found {found_count}/{len(subset_data)} prompts in superset")
    
    if missing_prompts:
        print(f"\n❌ MISSING PROMPTS ({len(missing_prompts)}):")
        for key in missing_prompts:
            print(f"  - {key}")
    
    if different_prompts:
        print(f"\n⚠️  DIFFERENT PROMPTS ({len(different_prompts)}):")
        for diff in different_prompts:
            print(f"  - {diff['key']}")
            for field, values in diff['differences'].items():
                print(f"    {field}: {values}")
    
    is_subset = len(missing_prompts) == 0 and len(different_prompts) == 0
    
    if is_subset:
        print(f"\n✅ SUCCESS: generate-prompts-mpi-serial.json IS a subset of generation-prompts.json")
    else:
        print(f"\n❌ FAILURE: generate-prompts-mpi-serial.json is NOT a subset of generation-prompts.json")
    
    # Additional statistics
    print(f"\n=== STATISTICS ===")
    print(f"Subset file has {len(subset_data)} prompts")
    print(f"Superset file has {len(superset_data)} prompts")
    print(f"Subset coverage: {found_count}/{len(subset_data)} ({found_count/len(subset_data)*100:.1f}%)")
    
    # Analyze parallelism models in subset
    subset_models = {}
    for prompt in subset_data:
        model = prompt.get('parallelism_model', 'unknown')
        subset_models[model] = subset_models.get(model, 0) + 1
    
    print(f"\nParallelism models in subset:")
    for model, count in sorted(subset_models.items()):
        print(f"  {model}: {count}")
    
    return is_subset

def find_differences(dict1, dict2):
    """Find differences between two dictionaries"""
    differences = {}
    
    all_keys = set(dict1.keys()) | set(dict2.keys())
    
    for key in all_keys:
        val1 = dict1.get(key, '<missing>')
        val2 = dict2.get(key, '<missing>')
        
        if val1 != val2:
            differences[key] = {'subset': val1, 'superset': val2}
    
    return differences

def analyze_unique_problems():
    """Analyze which unique problems are in the subset"""
    subset_data = load_json_file('prompts/generate-prompts-mpi-serial.json')
    
    if subset_data is None:
        return
    
    print(f"\n=== UNIQUE PROBLEMS IN SUBSET ===")
    
    problems = {}
    for prompt in subset_data:
        name = prompt.get('name', 'unknown')
        if name not in problems:
            problems[name] = []
        problems[name].append(prompt.get('parallelism_model', 'unknown'))
    
    print(f"Found {len(problems)} unique problems:")
    for problem, models in sorted(problems.items()):
        print(f"  {problem}: {', '.join(sorted(models))}")

if __name__ == "__main__":
    test_subset_relationship()
    analyze_unique_problems()