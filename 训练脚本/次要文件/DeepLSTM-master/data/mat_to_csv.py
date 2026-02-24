import scipy.io
import pandas as pd
import numpy as np
import os

def mat_to_csv(directory='.'):
    """
    Scans the specified directory for .mat files and converts their contents to CSVs.
    Each .mat file will have a corresponding folder created containing CSVs for its variables.
    """
    # Find all .mat files in the directory
    if directory == '.':
        directory = os.getcwd()
        
    mat_files = [f for f in os.listdir(directory) if f.endswith('.mat')]
    
    if not mat_files:
        print("No .mat files found in the directory.")
        return

    for mat_file in mat_files:
        print(f"Processing {mat_file}...")
        mat_path = os.path.join(directory, mat_file)
        
        try:
            # Load the .mat file
            mat = scipy.io.loadmat(mat_path)
            
            # Create a folder for the csv files derived from this mat file
            base_name = os.path.splitext(mat_file)[0]
            output_dir = os.path.join(directory, base_name + '_csvs')
            
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
                print(f"  Created directory: {output_dir}")
            
            for key, value in mat.items():
                # Skip internal meta-data keys
                if key.startswith('__'):
                    continue
                
                if isinstance(value, np.ndarray):
                    print(f"  Converting variable '{key}' (Shape: {value.shape})...")
                    
                    try:
                        # Handle different dimensions
                        if value.ndim == 0:
                            # Scalar
                            df = pd.DataFrame([value])
                            df.to_csv(os.path.join(output_dir, f"{key}.csv"), index=False, header=False)
                        
                        elif value.ndim <= 2:
                            # 1D or 2D array: Save directly
                            df = pd.DataFrame(value)
                            df.to_csv(os.path.join(output_dir, f"{key}.csv"), index=False, header=False)
                            
                        else:
                            # Higher dimensions: Flatten to 2D
                            # Strategy: Keep the last dimension as columns, flatten earlier dimensions into rows.
                            # e.g., (10, 20, 3) -> (200, 3)
                            # This is common for time-series data (Samples, Time, Features) -> (Samples*Time, Features)
                            new_rows = np.prod(value.shape[:-1])
                            new_cols = value.shape[-1]
                            
                            flattened = value.reshape((new_rows, new_cols))
                            df = pd.DataFrame(flattened)
                            
                            filename = f"{key}_flattened_{'x'.join(map(str, value.shape))}.csv"
                            df.to_csv(os.path.join(output_dir, filename), index=False, header=False)
                            print(f"    - Flattened higher-dim array to {flattened.shape} and saved as {filename}")

                    except Exception as e:
                        print(f"    - Error converting {key}: {e}")
                else:
                    print(f"  Skipping '{key}': Not a numpy array (Type: {type(value)})")
                    
            print(f"  Finished processing {mat_file}.\n")
            
        except Exception as e:
            print(f"Error loading or processing {mat_file}: {e}")

if __name__ == "__main__":
    # Use the script's location as the default directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mat_to_csv(script_dir)
