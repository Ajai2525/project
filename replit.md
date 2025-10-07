# Overview

This is a Customer Segmentation application built with Streamlit that enables users to discover meaningful customer segments using machine learning clustering techniques. The application provides an interactive interface for uploading customer data, applying various clustering algorithms (K-Means, DBSCAN, Agglomerative Clustering), and visualizing the results through interactive charts and analysis.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Framework**: Streamlit-based web application with a single-page architecture
- **Layout**: Wide layout with expandable sidebar for controls and main content area for visualizations
- **State Management**: Uses Streamlit's session_state to persist data across reruns (stores uploaded data, clustered results, and cluster models)
- **UI Components**: File uploader for CSV data, interactive controls in sidebar, and main content area for results display

## Data Processing Pipeline
- **Data Input**: CSV file upload mechanism for customer data
- **Preprocessing**: Multiple scaling options available (StandardScaler, MinMaxScaler, RobustScaler) to normalize features before clustering
- **Feature Engineering**: Expects numeric customer features (Age, Income, Spending Score, etc.)

## Machine Learning Architecture
- **Clustering Algorithms**:
  - K-Means: Partition-based clustering for well-separated spherical clusters
  - DBSCAN: Density-based clustering for arbitrary-shaped clusters and outlier detection
  - Agglomerative Clustering: Hierarchical clustering with dendrogram support
- **Evaluation Metrics**: 
  - Silhouette Score: Measures cluster cohesion and separation
  - Davies-Bouldin Score: Lower values indicate better cluster separation
- **Scikit-learn Integration**: Core ML library for clustering algorithms and preprocessing

## Visualization Strategy
- **Plotting Libraries**: 
  - Matplotlib/Seaborn: Static visualizations for exploratory analysis
  - Plotly: Interactive charts for dynamic cluster exploration
- **Hierarchical Clustering**: Scipy for dendrogram generation to visualize cluster relationships

## Error Handling
- **Warnings**: Suppressed to provide cleaner user experience
- **Data Validation**: Expected to handle CSV parsing errors during upload

# External Dependencies

## Python Libraries
- **streamlit**: Web application framework and UI components
- **pandas**: Data manipulation and CSV processing
- **numpy**: Numerical computations
- **matplotlib**: Static plotting library
- **seaborn**: Statistical data visualization
- **plotly**: Interactive visualization library (express and graph_objects modules)
- **scikit-learn**: Machine learning algorithms (clustering, preprocessing, metrics)
- **scipy**: Scientific computing (hierarchical clustering utilities)

## Data Requirements
- **Input Format**: CSV files with numeric customer features
- **Expected Features**: Customer attributes like Age, Income, Spending Score (configurable based on upload)

## Development Tools
- **warnings**: Python standard library for controlling warning display
- **io**: Python standard library for in-memory file operations