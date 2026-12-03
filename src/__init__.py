import numpy as np 
import pandas as pd 
from src.data import DataModule 
  
dm = DataModule("../data/astana_rent_class.csv") 
df = dm.load() 
print(df.shape) 
print(df[DataModule.NUM_COLS + DataModule.CAT_COLS].isna().sum()) 
X_train, X_test, y_train, y_test = dm.split() 
print(X_train.shape, X_test.shape)