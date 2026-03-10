#!/usr/bin/env python3
import os
import sys
import django

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
sys.path.insert(0, '/home/humura/Documents/workings/Year 3/ML/vehicles-prediction')
django.setup()

import pandas as pd
from predictor.data_exploration import create_rwanda_map

print("Loading data...")
df = pd.read_csv('dummy-data/vehicles_ml_dataset.csv')
print(f"Data shape: {df.shape}")
print(f"Districts: {df['district'].nunique()}")

print("\nGenerating map...")
try:
    html = create_rwanda_map(df)
    print("✓ Map generated successfully!")
    print(f"HTML length: {len(html)} characters")
    
    # Save to file for inspection
    with open('/tmp/test_map.html', 'w') as f:
        f.write(html)
    print("✓ Map saved to /tmp/test_map.html")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
