import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# This script performs exploratory data analysis on the solar radiation data.

def perform_pca_kmeans(df):
    """
    Performs PCA and K-Means clustering on the data and visualizes the results.

    Args:
        df (pd.DataFrame): The DataFrame containing the data.
    """
    print("\nPerforming PCA and K-Means clustering...")

    # Select features for clustering
    features = ['allsky_sfc_sw_dwn', 'ws10m', 't2m']
    X = df[features]

    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- PCA ---
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    print("PCA completed.")

    # --- K-Means ---
    # Use the elbow method to find the optimal number of clusters
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=0)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    # Find the optimal number of clusters (the "elbow")
    # For simplicity, we'll visually inspect the plot and choose a value.
    # In a more advanced implementation, this could be automated.
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, 11), wcss)
    plt.title('Elbow Method')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.savefig('kmeans_elbow.png')
    print("Elbow method plot saved to kmeans_elbow.png.")
    
    # Let's assume the elbow is at 3 clusters for this example
    n_clusters = 3
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', max_iter=300, n_init=10, random_state=0)
    y_kmeans = kmeans.fit_predict(X_scaled)
    print(f"K-Means completed with {n_clusters} clusters.")

    # --- Visualization ---
    plt.figure(figsize=(10, 7))
    colors = ['red', 'blue', 'green', 'cyan', 'magenta']
    for i in range(n_clusters):
        plt.scatter(X_pca[y_kmeans == i, 0], X_pca[y_kmeans == i, 1], s=100, c=colors[i], label=f'Cluster {i+1}')

    plt.title('Clusters of Solar Radiation Data (PCA)')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend()
    plt.savefig('pca_kmeans_clusters.png')
    print("PCA K-Means cluster plot saved to pca_kmeans_clusters.png.")


def perform_eda(filename="solar_radiation_data.csv"):
    """
    Loads the data and performs exploratory data analysis.

    Args:
        filename (str): The name of the CSV file to load.
    """
    # Load the data
    try:
        df = pd.read_csv(filename)
        print(f"Successfully loaded {filename}.")
    except FileNotFoundError:
        print(f"Error: {filename} not found. Please run data_retrieval.py first.")
        return

    # Print the first few rows
    print("\nFirst 5 rows of the data:")
    print(df.head())

    # Print DataFrame info
    print("\nDataFrame Info:")
    df.info()

    # Print descriptive statistics
    print("\nDescriptive Statistics:")
    print(df.describe())

    # Print correlation matrix
    print("\nCorrelation Matrix:")
    # Convert date to numeric for correlation calculation
    df['date_numeric'] = pd.to_datetime(df['date']).astype(int)
    print(df[['latitude', 'longitude', 'date_numeric', 'allsky_sfc_sw_dwn', 'ws10m', 't2m']].corr())

    # Perform PCA and K-Means
    perform_pca_kmeans(df.copy())


if __name__ == "__main__":
    perform_eda()