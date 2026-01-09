import json

def analyze_json(filename):
    """
    Reads a JSON file and counts outputs by build, run, and valid status.
    """
    with open(filename, 'r') as f:
        data = json.load(f)
    
    build_count = 0
    run_count = 0
    valid_count = 0
    total_outputs = 0
    
    # Check if data is a list or dict
    if isinstance(data, list):
        outputs = data
    elif isinstance(data, dict) and 'outputs' in data:
        outputs = data['outputs']
    else:
        outputs = [data]
    
    for output in outputs:
        if total_outputs == 0:
            print
        total_outputs += 1
        
        # Check build status
        if output.get('build', False):
            build_count += 1
        
        # Check run status
        if output.get('run', False):
            run_count += 1
        
        # Check valid status
        if output.get('valid', False):
            valid_count += 1
    
    # Print results
    print(f"Total outputs: {total_outputs}")
    print(f"Build: {build_count} ({build_count/total_outputs*100:.1f}%)")
    print(f"Run: {run_count} ({run_count/total_outputs*100:.1f}%)")
    print(f"Valid: {valid_count} ({valid_count/total_outputs*100:.1f}%)")

if __name__ == "__main__":
    # Replace 'your_file.json' with your actual filename
    analyze_json('../testRes/CUDA_Kokkos_results_10.json')