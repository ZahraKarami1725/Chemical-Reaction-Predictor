# -*- coding: utf-8 -*-
"""
Chemical Reaction Product Prediction using Machine Learning

This script trains and evaluates several machine learning models to predict the
major product of chemical reactions from the USPTO-50k dataset.

The workflow is as follows:
1.  Download and load the USPTO-50k dataset.
2.  Preprocess the reaction SMILES strings.
3.  Featurize reactants and products using Morgan Fingerprints.
4.  Train three different models: RandomForest, KNN, and MLP.
5.  Evaluate the models using Tanimoto Similarity.
6.  Demonstrate prediction on a new, unseen reaction.
"""

# =============================================================================
# 1. SETUP AND IMPORTS
# =============================================================================
import os
import pandas as pd
import numpy as np
from tqdm import tqdm

# RDKit for cheminformatics
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

# Scikit-learn for machine learning
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import jaccard_score

# For downloading the dataset
import requests
import zipfile
from io import BytesIO

# --- Configuration ---
FP_SIZE = 2048  # Size of the Morgan Fingerprint
FP_RADIUS = 2   # Radius of the Morgan Fingerprint

# =============================================================================
# 2. DATA LOADING AND EXPLORATION
# =============================================================================
def download_and_extract_uspto_50k(path="."):
    """Downloads and extracts the USPTO-50k dataset."""
    url = "https://github.com/rxn4chemistry/rxn-predictor/raw/master/data/uspto_50k.zip"
    data_path = os.path.join(path, "USPTO_50k")
    
    if os.path.exists(data_path):
        print("Dataset already exists. Skipping download.")
        return data_path
        
    print(f"Downloading dataset from {url}...")
    response = requests.get(url)
    zip_file = zipfile.ZipFile(BytesIO(response.content))
    
    print(f"Extracting dataset to {data_path}...")
    zip_file.extractall(path)
    print("Download and extraction complete.")
    return data_path

def load_dataset(data_path):
    """Loads train, validation, and test sets and combines them."""
    print("Loading raw data files...")
    df_train = pd.read_csv(os.path.join(data_path, "raw_train.csv"))
    df_valid = pd.read_csv(os.path.join(data_path, "raw_val.csv"))
    df_test = pd.read_csv(os.path.join(data_path, "raw_test.csv"))
    
    # Combine all parts into a single DataFrame
    df = pd.concat([df_train, df_valid, df_test], ignore_index=True)
    print(f"Total reactions loaded: {len(df)}")
    return df

# =============================================================================
# 3. PREPROCESSING AND FEATURIZATION
# =============================================================================
def smiles_to_fp(smiles, fp_size=FP_SIZE, radius=FP_RADIUS):
    """Converts a SMILES string to a Morgan Fingerprint."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=fp_size)

def process_reaction(reaction_smiles):
    """
    Parses a reaction SMILES string and generates fingerprints for reactants and products.
    Returns (reactant_fp, product_fp).
    """
    try:
        reactants_smiles, product_smiles = reaction_smiles.split(">>")
        
        # We only consider the main product (first one)
        product_smiles = product_smiles.split(".")[0]

        # Generate fingerprints
        reactants_fp = smiles_to_fp(reactants_smiles)
        product_fp = smiles_to_fp(product_smiles)

        if reactants_fp is not None and product_fp is not None:
            return np.array(reactants_fp), np.array(product_fp)
        else:
            return None, None
    except:
        return None, None

def featurize_dataset(df):
    """Applies featurization to the entire dataset."""
    X = []  # Reactant fingerprints
    y = []  # Product fingerprints

    print("Featurizing reactions (this may take a few minutes)...")
    for reaction in tqdm(df['reactants>reagents>production']):
        x_fp, y_fp = process_reaction(reaction)
        if x_fp is not None:
            X.append(x_fp)
            y.append(y_fp)
            
    print(f"Successfully featurized {len(X)} out of {len(df)} reactions.")
    return np.array(X), np.array(y)

# =============================================================================
# 4. MODEL TRAINING AND COMPARISON
# =============================================================================
def train_and_evaluate_models(X_train, y_train, X_test, y_test):
    """Trains and evaluates a dictionary of models."""
    
    # Define the models to be compared
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(128,), max_iter=50, random_state=42, early_stopping=True)
    }

    results = {}

    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        
        # Wrap the base model in MultiOutputClassifier for multi-label prediction
        multi_output_model = MultiOutputClassifier(model, n_jobs=-1)
        
        # Train the model
        multi_output_model.fit(X_train, y_train)
        
        # Make predictions on the test set
        print(f"Evaluating {name}...")
        y_pred = multi_output_model.predict(X_test)
        
        # Calculate average Tanimoto Similarity (Jaccard Score for binary vectors)
        # We calculate it sample by sample and then average
        tanimoto_scores = [jaccard_score(y_test[i], y_pred[i], average='binary') for i in range(len(y_test))]
        avg_tanimoto = np.mean(tanimoto_scores)
        
        results[name] = avg_tanimoto
        print(f"Average Tanimoto Similarity for {name}: {avg_tanimoto:.4f}")
        
    return results

# =============================================================================
# 5. PREDICTION ON A NEW SAMPLE
# =============================================================================
def predict_product_from_reactants(reactants_smiles, model, candidate_pool):
    """
    Predicts the product for a new reactant SMILES.
    
    Since the model predicts a fingerprint, we search a pool of candidate
    molecules to find the one with the most similar fingerprint.
    """
    # 1. Featurize the input reactants
    reactant_fp_np = np.array(smiles_to_fp(reactants_smiles))
    if reactant_fp_np is None:
        print("Invalid reactant SMILES.")
        return None

    # 2. Predict the product fingerprint
    predicted_fp_np = model.predict(reactant_fp_np.reshape(1, -1))[0]
    
    # Convert numpy array back to RDKit fingerprint object for similarity search
    predicted_fp_rdkit = DataStructs.ExplicitBitVect(FP_SIZE)
    predicted_fp_rdkit.SetBitsFromList(np.where(predicted_fp_np == 1)[0])

    # 3. Search for the best match in the candidate pool
    best_match_smiles = None
    highest_similarity = -1

    for candidate_smiles, candidate_fp in candidate_pool:
        similarity = DataStructs.TanimotoSimilarity(predicted_fp_rdkit, candidate_fp)
        if similarity > highest_similarity:
            highest_similarity = similarity
            best_match_smiles = candidate_smiles
            
    return best_match_smiles, highest_similarity

# =============================================================================
# MAIN EXECUTION SCRIPT
# =============================================================================
if __name__ == "__main__":
    # --- Step 1: Load Data ---
    data_dir = download_and_extract_uspto_50k()
    # Correcting column name based on common file versions. Update if necessary.
    df = load_dataset(data_dir).rename(columns={'id': 'reaction_id', 'reaction_smiles': 'reactants>reagents>production'})
    print("\nDataset Head:")
    print(df.head())
    
    # --- Step 2: Featurize ---
    X, y = featurize_dataset(df)
    
    # --- Step 3: Split Data ---
    # We'll use a smaller subset for faster demonstration. For a full run, use the whole dataset.
    # For a portfolio, it's better to run on the full dataset and report the time taken.
    sample_size = 10000 # Use all ~50k for best results, but this is faster
    X_sample, _, y_sample, _ = train_test_split(X, y, train_size=sample_size, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X_sample, y_sample, test_size=0.2, random_state=42)
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # --- Step 4: Train and Compare Models ---
    model_results = train_and_evaluate_models(X_train, y_train, X_test, y_test)
    
    # --- Step 5: Final Evaluation and Selection ---
    print("\n--- Model Comparison Summary ---")
    best_model_name = ""
    best_score = -1
    for name, score in model_results.items():
        print(f"{name}: Average Tanimoto Similarity = {score:.4f}")
        if score > best_score:
            best_score = score
            best_model_name = name
            
    print(f"\nBest performing model: {best_model_name}")

    # --- Step 6: Retrain the best model on all available data and demonstrate prediction ---
    print(f"\nRetraining the best model ({best_model_name}) on the full sampled dataset for prediction...")
    
    # Select the best model class
    best_model_class = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(128,), max_iter=50, random_state=42, early_stopping=True)
    }[best_model_name]
    
    final_model = MultiOutputClassifier(best_model_class, n_jobs=-1)
    final_model.fit(X_sample, y_sample) # Train on the whole sample
    print("Final model trained.")
    
    # --- Step 7: Prediction Demonstration ---
    # Create a candidate pool for similarity search from the test set products
    print("Creating a candidate pool for prediction search...")
    test_products_smiles = [reaction.split(">>")[1].split(".")[0] for reaction in df.loc[X_test.index]['reactants>reagents>production']]
    candidate_pool = []
    for smiles in set(test_products_smiles): # Use set to avoid duplicates
        fp = smiles_to_fp(smiles)
        if fp:
            candidate_pool.append((smiles, fp))

    # Example: A Diels-Alder reaction (reactants should be a single SMILES string)
    # Butadiene + Ethene
    new_reaction_reactants = "C=CC=C.C=C" 
    
    predicted_smiles, similarity = predict_product_from_reactants(new_reaction_reactants, final_model, candidate_pool)
    
    print("\n--- Prediction on a New Reaction ---")
    print(f"Input Reactants: {new_reaction_reactants}")
    print(f"Predicted Product SMILES: {predicted_smiles}")
    print(f"Confidence (Tanimoto similarity to predicted fingerprint): {similarity:.4f}")
    
    # The expected product is Cyclohexene: C1=CCCCC1
    print(f"Expected Product SMILES: C1=CCCCC1")