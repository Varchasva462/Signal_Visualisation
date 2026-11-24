import numpy as np
import pandas as pd

def generate_sine_wave_csv(filename="sine_wave_data.csv", num_samples=1000):
   
    time = np.linspace(0, 10, num_samples)
    
    #Generating the sine wave values based on the time array
    values = np.sin(2 * np.pi * 1 * time) # 1 Hz sine wave frequency
    
    df = pd.DataFrame({
        'Timestamp': time,
        'SensorValue': values
    })
    
    df.to_csv(filename, index=False)
    print(f"Successfully generated {filename}")

if __name__ == "__main__":
    generate_sine_wave_csv()