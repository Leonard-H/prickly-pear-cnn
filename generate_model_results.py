from plot_accuracy_trends import flatten_verified_classifications
import torch
import numpy as np
from torch.utils.data import DataLoader
from model import load_model, device
from AnimalDataset import AnimalDataset
from plot_accuracy_trends import get_shannon_entropy

def generate_model_results(model, dataloader, df_lookup, normalize_entropy=False):
    """
    Generate model results for entropy analysis.
    
    Args:
        model: Trained PyTorch model
        dataloader: DataLoader for test data
        df_lookup: AnimalDataset or DataFrame with test data info for entropy calculation
    
    Returns:
        List of tuples: (entropy, correct) where:
        - entropy: Shannon entropy of volunteer classifications for this subject
        - correct: 1 if model prediction was correct, 0 if incorrect
    """
    model.eval()
    entropy_results = []
    
    # Handle different input types for df_lookup
    if hasattr(df_lookup, 'df'):
        dataframe = df_lookup.df
    elif hasattr(df_lookup, 'iterrows'):
        dataframe = df_lookup
    else:
        raise ValueError(f"df_lookup must be a pandas DataFrame or an AnimalDataset with a .df attribute")
    
    with torch.no_grad():
        batch_idx = 0
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            # Get model predictions
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            # Convert to CPU and numpy
            predicted_np = predicted.cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            # Process each sample in the batch
            for i in range(len(predicted_np)):
                # Calculate the actual index in the original dataset
                actual_idx = batch_idx * dataloader.batch_size + i
                
                if actual_idx < len(dataframe):
                    # Get the corresponding row from the dataframe
                    row = dataframe.iloc[actual_idx]
                    
                    # Calculate Shannon entropy for this subject
                    entropy_val = get_shannon_entropy(row)
                                     
                    # Check if prediction is correct
                    is_correct = 1 if predicted_np[i] == labels_np[i] else 0
                    
                    # Store as tuple (entropy, correct)
                    entropy_results.append((entropy_val, is_correct))
                    
            batch_idx += 1
    
    return entropy_results


def generate_full_model_results(model, dataloader, df_lookup):
    """
    Generate the full tuple of results needed for downstream entropy analysis.
    
    Args:
        model: Trained PyTorch model
        dataloader: DataLoader for test data
        df_lookup: AnimalDataset or DataFrame with test data info for entropy calculation
    
    Returns:
        List of tuples: (subject_id, entropy, correct, true_species, predicted_species)
    """
    model.eval()
    entropy_results = []
    
    # Handle different input types for df_lookup
    if hasattr(df_lookup, 'df'):
        dataframe = df_lookup.df
    elif hasattr(df_lookup, 'iterrows'):
        dataframe = df_lookup
    else:
        raise ValueError("df_lookup must be a pandas DataFrame or an AnimalDataset with a .df attribute")

    # Determine which column stores the species name so we can translate labels to strings.
    species_column = None
    if hasattr(dataframe, "columns"):
        for candidate in ("species", "Species", "TrueSpecies", "TrueSpeciesName"):
            if candidate in dataframe.columns:
                species_column = candidate
                break
    if species_column is None:
        raise ValueError("df_lookup must contain a species column (e.g. 'species' or 'TrueSpecies').")
    if 'label' not in dataframe.columns:
        raise ValueError("df_lookup must contain a numeric 'label' column for model targets.")

    label_to_species = (
        dataframe[['label', species_column]]
        .drop_duplicates(subset='label')
        .set_index('label')[species_column]
        .to_dict()
    )
    
    with torch.no_grad():
        batch_idx = 0
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            # Get model predictions
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            # Convert to CPU and numpy
            predicted_np = predicted.cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            # Process each sample in the batch
            for i in range(len(predicted_np)):
                # Calculate the actual index in the original dataset
                actual_idx = batch_idx * dataloader.batch_size + i
                
                if actual_idx < len(dataframe):
                    # Get the corresponding row from the dataframe
                    row = dataframe.iloc[actual_idx]
                    
                    # Calculate Shannon entropy for this subject
                    entropy_val = get_shannon_entropy(row)
                    
                    # Check if prediction is correct
                    is_correct = 1 if predicted_np[i] == labels_np[i] else 0

                    subject_id = (
                        row['subject_id']
                        if 'subject_id' in row
                        else row.get('CaptureEventID', actual_idx)
                    )
                    true_species = row[species_column]
                    predicted_species = label_to_species.get(
                        int(predicted_np[i])
                    )
                    if predicted_species is None:
                        raise KeyError(
                            f"Predicted label {predicted_np[i]} not found in label_to_species mapping."
                        )
                    
                    entropy_results.append(
                        (subject_id, entropy_val, is_correct, true_species, predicted_species)
                    )
                    
            batch_idx += 1
    
    return entropy_results


def generate_model_results_wrong_and_different(model, dataloader, df_lookup):
    """
    Generate model results for volunteer disagreement analysis.
    Args:
        model: Trained PyTorch model
        dataloader: DataLoader for test data
        df_lookup: AnimalDataset or DataFrame with test data info
        idx_to_species: Dictionary mapping class indices to species names
    Returns:
        List of tuples: (n_wrong_classifications, n_different_classifications, correct)
        - n_wrong_classifications: Number of volunteer classifications not matching the true species
        - n_different_classifications: Number of different species in volunteer classifications
        - correct: 1 if model prediction was correct, 0 if incorrect
    """
    model.eval()
    results = []

    # Handle different input types for df_lookup
    if hasattr(df_lookup, 'df'):
        dataframe = df_lookup.df
    elif hasattr(df_lookup, 'iterrows'):
        dataframe = df_lookup
    else:
        raise ValueError(f"df_lookup must be a pandas DataFrame or an AnimalDataset with a .df attribute")

    with torch.no_grad():
        batch_idx = 0
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            predicted_np = predicted.cpu().numpy()
            labels_np = labels.cpu().numpy()

            for i in range(len(predicted_np)):
                actual_idx = batch_idx * dataloader.batch_size + i
                if actual_idx < len(dataframe):
                    row = dataframe.iloc[actual_idx]
                    true_species = row['species'] if 'species' in row else row['TrueSpecies']
                    classifications = row['Classifications']
                    volunteer_array = flatten_verified_classifications(true_species, classifications)
                    n_wrong = sum(1 for c in volunteer_array if c != true_species)
                    n_different = len(set(volunteer_array))
                    is_correct = 1 if predicted_np[i] == labels_np[i] else 0
                    results.append((n_wrong, n_different, is_correct))
            batch_idx += 1

    return results
