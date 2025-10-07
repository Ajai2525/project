import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
import io
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Customer Segmentation App",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    st.title("🎯 Customer Segmentation with Machine Learning")
    st.markdown("Upload your customer data and discover meaningful segments using advanced clustering techniques.")
    
    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'clustered_data' not in st.session_state:
        st.session_state.clustered_data = None
    if 'cluster_model' not in st.session_state:
        st.session_state.cluster_model = None
    
    # Sidebar
    with st.sidebar:
        st.header("📋 Controls")
        
        # File upload
        st.subheader("1. Upload Data")
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type="csv",
            help="Upload a CSV file containing customer data with numeric features like Age, Income, Spending Score, etc."
        )
        
        if uploaded_file is not None:
            try:
                st.session_state.data = pd.read_csv(uploaded_file)
                st.success(f"✅ File uploaded successfully!")
                st.info(f"📊 Shape: {st.session_state.data.shape[0]} rows × {st.session_state.data.shape[1]} columns")
            except Exception as e:
                st.error(f"❌ Error loading file: {str(e)}")
                st.session_state.data = None
    
    # Main content area
    if st.session_state.data is not None:
        data = st.session_state.data
        
        # Data Overview Section
        st.header("📈 Data Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Rows", data.shape[0])
        
        with col2:
            st.metric("Total Columns", data.shape[1])
        
        with col3:
            missing_values = data.isnull().sum().sum()
            st.metric("Missing Values", missing_values)
        
        with col4:
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            st.metric("Numeric Columns", len(numeric_cols))
        
        # Display data sample and basic info
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📋 Data Sample")
            st.dataframe(data.head(10), use_container_width=True)
        
        with col2:
            st.subheader("📊 Summary Statistics")
            if len(numeric_cols) > 0:
                st.dataframe(data[numeric_cols].describe(), use_container_width=True)
            else:
                st.warning("No numeric columns found for summary statistics.")
        
        # Missing values details
        if missing_values > 0:
            st.subheader("🔍 Missing Values by Column")
            missing_df = pd.DataFrame({
                'Column': data.columns,
                'Missing Count': data.isnull().sum(),
                'Missing Percentage': (data.isnull().sum() / len(data) * 100).round(2)
            })
            missing_df = missing_df[missing_df['Missing Count'] > 0]
            st.dataframe(missing_df, use_container_width=True)
        
        # EDA Section
        if len(numeric_cols) > 0:
            st.header("🔍 Exploratory Data Analysis")
            
            # Correlation heatmap
            st.subheader("🌡️ Correlation Heatmap")
            fig, ax = plt.subplots(figsize=(10, 8))
            correlation_matrix = data[numeric_cols].corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                       square=True, linewidths=0.5, ax=ax)
            plt.title("Feature Correlation Matrix")
            st.pyplot(fig)
            plt.close()
            
            # Distribution plots
            st.subheader("📊 Feature Distributions")
            n_cols = min(3, len(numeric_cols))
            n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
            axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
            
            for i, col in enumerate(numeric_cols):
                if i < len(axes):
                    axes[i].hist(data[col].dropna(), bins=20, alpha=0.7, color='skyblue', edgecolor='black')
                    axes[i].set_title(f'Distribution of {col}')
                    axes[i].set_xlabel(col)
                    axes[i].set_ylabel('Frequency')
            
            # Hide unused subplots
            for i in range(len(numeric_cols), len(axes)):
                axes[i].set_visible(False)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Scatter plot matrix for key variables
            if len(numeric_cols) >= 2:
                st.subheader("🎯 Pairwise Scatter Plots")
                selected_features_viz = st.multiselect(
                    "Select features for pairwise visualization (max 4 for readability):",
                    numeric_cols.tolist(),
                    default=numeric_cols.tolist()[:min(4, len(numeric_cols))]
                )
                
                if len(selected_features_viz) >= 2:
                    fig = px.scatter_matrix(
                        data,
                        dimensions=selected_features_viz,
                        title="Pairwise Scatter Plot Matrix"
                    )
                    fig.update_layout(height=600)
                    st.plotly_chart(fig, use_container_width=True)
        
        # Clustering Section
        if len(numeric_cols) >= 2:
            st.header("🎯 Clustering Analysis")
            
            # Sidebar controls for clustering
            with st.sidebar:
                st.subheader("2. Clustering Settings")
                
                # Algorithm selection
                algorithm = st.selectbox(
                    "Clustering Algorithm:",
                    ["K-Means", "DBSCAN", "Hierarchical"],
                    help="Choose the clustering algorithm to use"
                )
                
                # Feature selection
                selected_features = st.multiselect(
                    "Select features for clustering:",
                    numeric_cols.tolist(),
                    default=numeric_cols.tolist()[:min(3, len(numeric_cols))],
                    help="Choose the numeric features to use for customer segmentation"
                )
                
                # Data preprocessing options
                st.markdown("---")
                st.markdown("**🔧 Data Preprocessing**")
                
                # Scaling method
                scaling_method = st.selectbox(
                    "Scaling Method:",
                    ["Standard Scaler", "Min-Max Scaler", "Robust Scaler"],
                    help="Standard: mean=0, std=1 | Min-Max: scales to [0,1] | Robust: resistant to outliers"
                )
                
                # Outlier removal
                remove_outliers = st.checkbox(
                    "Remove Outliers (IQR method)",
                    value=False,
                    help="Remove data points beyond 1.5 * IQR from Q1 and Q3"
                )
                
                st.markdown("---")
                
                # Algorithm-specific parameters
                if algorithm == "K-Means":
                    # Elbow method toggle
                    show_elbow = st.checkbox(
                        "📊 Show Elbow Method",
                        value=False,
                        help="Visualize the optimal number of clusters using the elbow method"
                    )
                    
                    # Number of clusters
                    n_clusters = st.slider(
                        "Number of clusters (k):",
                        min_value=2,
                        max_value=10,
                        value=3,
                        help="Select the number of customer segments to create"
                    )
                elif algorithm == "DBSCAN":
                    show_elbow = False
                    # DBSCAN parameters
                    eps = st.slider(
                        "Epsilon (eps):",
                        min_value=0.1,
                        max_value=5.0,
                        value=0.5,
                        step=0.1,
                        help="Maximum distance between two samples to be considered neighbors"
                    )
                    
                    min_samples = st.slider(
                        "Min Samples:",
                        min_value=2,
                        max_value=20,
                        value=5,
                        help="Minimum number of samples in a neighborhood to form a core point"
                    )
                else:  # Hierarchical
                    show_elbow = False
                    n_clusters = st.slider(
                        "Number of clusters:",
                        min_value=2,
                        max_value=10,
                        value=3,
                        help="Select the number of customer segments to create"
                    )
                    
                    linkage_method = st.selectbox(
                        "Linkage Method:",
                        ["ward", "complete", "average", "single"],
                        help="Linkage criterion to use for hierarchical clustering"
                    )
                    
                    show_dendrogram = st.checkbox(
                        "📊 Show Dendrogram",
                        value=False,
                        help="Visualize hierarchical clustering structure"
                    )
                
                # Clustering button
                run_clustering = st.button("🚀 Run Clustering", type="primary")
            
            if len(selected_features) >= 2:
                # Elbow Method Visualization
                if show_elbow:
                    st.subheader("📈 Elbow Method - Optimal K Selection")
                    st.markdown("The elbow method helps determine the optimal number of clusters by plotting the within-cluster sum of squares (WCSS) against the number of clusters.")
                    
                    # Prepare data
                    clustering_data = data[selected_features].copy()
                    if clustering_data.isnull().sum().sum() > 0:
                        clustering_data = clustering_data.fillna(clustering_data.median())
                    
                    scaler_temp = StandardScaler()
                    scaled_data_temp = scaler_temp.fit_transform(clustering_data)
                    
                    # Calculate WCSS for different k values
                    with st.spinner("📊 Calculating elbow method..."):
                        k_range = range(2, 11)
                        wcss = []
                        silhouette_scores = []
                        
                        for k in k_range:
                            kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
                            labels = kmeans_temp.fit_predict(scaled_data_temp)
                            wcss.append(kmeans_temp.inertia_)
                            if k > 1:
                                silhouette_scores.append(silhouette_score(scaled_data_temp, labels))
                    
                    # Create elbow plot
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig_elbow = go.Figure()
                        fig_elbow.add_trace(go.Scatter(
                            x=list(k_range),
                            y=wcss,
                            mode='lines+markers',
                            marker=dict(size=10, color='blue'),
                            line=dict(color='blue', width=2),
                            name='WCSS'
                        ))
                        fig_elbow.update_layout(
                            title='Elbow Method - Within-Cluster Sum of Squares',
                            xaxis_title='Number of Clusters (k)',
                            yaxis_title='WCSS',
                            height=400
                        )
                        st.plotly_chart(fig_elbow, use_container_width=True)
                        st.caption("Look for the 'elbow' point where the rate of decrease sharply changes")
                    
                    with col2:
                        fig_silhouette = go.Figure()
                        fig_silhouette.add_trace(go.Scatter(
                            x=list(k_range),
                            y=silhouette_scores,
                            mode='lines+markers',
                            marker=dict(size=10, color='green'),
                            line=dict(color='green', width=2),
                            name='Silhouette Score'
                        ))
                        fig_silhouette.update_layout(
                            title='Silhouette Score by Number of Clusters',
                            xaxis_title='Number of Clusters (k)',
                            yaxis_title='Silhouette Score',
                            height=400
                        )
                        st.plotly_chart(fig_silhouette, use_container_width=True)
                        st.caption("Higher values indicate better-defined clusters")
                    
                    # Find optimal k suggestion
                    optimal_k_idx = silhouette_scores.index(max(silhouette_scores)) + 2
                    st.info(f"💡 **Suggestion:** Based on silhouette score, k={optimal_k_idx} appears optimal. However, also consider the elbow in the WCSS plot and your business requirements.")
                
                # Dendrogram Visualization (for Hierarchical clustering)
                if algorithm == "Hierarchical" and 'show_dendrogram' in locals() and show_dendrogram:
                    st.subheader("🌳 Dendrogram - Hierarchical Clustering Structure")
                    st.markdown("The dendrogram shows how clusters are merged in hierarchical clustering. The height indicates the distance between merged clusters.")
                    
                    # Prepare data
                    clustering_data = data[selected_features].copy()
                    if clustering_data.isnull().sum().sum() > 0:
                        clustering_data = clustering_data.fillna(clustering_data.median())
                    
                    # Scale data
                    if scaling_method == "Standard Scaler":
                        scaler_temp = StandardScaler()
                    elif scaling_method == "Min-Max Scaler":
                        scaler_temp = MinMaxScaler()
                    else:
                        scaler_temp = RobustScaler()
                    
                    scaled_data_temp = scaler_temp.fit_transform(clustering_data)
                    
                    # Limit samples for dendrogram visualization (for performance)
                    max_samples = min(100, len(scaled_data_temp))
                    if len(scaled_data_temp) > max_samples:
                        sample_idx = np.random.choice(len(scaled_data_temp), max_samples, replace=False)
                        scaled_sample = scaled_data_temp[sample_idx]
                        st.info(f"📊 Showing dendrogram for {max_samples} randomly sampled points (from {len(scaled_data_temp)} total)")
                    else:
                        scaled_sample = scaled_data_temp
                    
                    # Create dendrogram
                    with st.spinner("🌳 Creating dendrogram..."):
                        linkage_matrix = scipy_linkage(scaled_sample, method=linkage_method)
                        
                        fig, ax = plt.subplots(figsize=(12, 6))
                        dendrogram(linkage_matrix, ax=ax, color_threshold=0)
                        ax.set_title(f"Hierarchical Clustering Dendrogram ({linkage_method.capitalize()} Linkage)")
                        ax.set_xlabel("Sample Index")
                        ax.set_ylabel("Distance")
                        st.pyplot(fig)
                        plt.close()
                        
                        st.caption("The horizontal lines represent cluster merges. Cut at different heights to get different numbers of clusters.")
                
                if run_clustering:
                    # Prepare data for clustering
                    clustering_data = data[selected_features].copy()
                    original_size = len(clustering_data)
                    
                    # Handle missing values
                    if clustering_data.isnull().sum().sum() > 0:
                        st.warning("⚠️ Missing values detected. Filling with median values.")
                        clustering_data = clustering_data.fillna(clustering_data.median())
                    
                    # Remove outliers if selected
                    if remove_outliers:
                        outlier_mask = pd.Series([True] * len(clustering_data))
                        for col in selected_features:
                            Q1 = clustering_data[col].quantile(0.25)
                            Q3 = clustering_data[col].quantile(0.75)
                            IQR = Q3 - Q1
                            lower_bound = Q1 - 1.5 * IQR
                            upper_bound = Q3 + 1.5 * IQR
                            outlier_mask &= (clustering_data[col] >= lower_bound) & (clustering_data[col] <= upper_bound)
                        
                        clustering_data = clustering_data[outlier_mask]
                        removed_count = original_size - len(clustering_data)
                        if removed_count > 0:
                            st.info(f"🧹 Removed {removed_count} outliers ({removed_count/original_size*100:.1f}% of data)")
                    
                    # Validate sufficient data remains
                    min_samples_required = n_clusters if algorithm != "DBSCAN" else 2
                    if len(clustering_data) < min_samples_required:
                        st.error(f"❌ Insufficient data for clustering! After preprocessing, only {len(clustering_data)} samples remain. Need at least {min_samples_required} samples. Try disabling outlier removal or using different parameters.")
                        st.stop()
                    
                    if len(clustering_data) == 0:
                        st.error("❌ No data remaining after outlier removal! Please disable outlier removal or adjust preprocessing settings.")
                        st.stop()
                    
                    # Select appropriate scaler
                    if scaling_method == "Standard Scaler":
                        scaler = StandardScaler()
                    elif scaling_method == "Min-Max Scaler":
                        scaler = MinMaxScaler()
                    else:  # Robust Scaler
                        scaler = RobustScaler()
                    
                    scaled_data = scaler.fit_transform(clustering_data)
                    
                    # Apply clustering algorithm
                    if algorithm == "K-Means":
                        with st.spinner("🔄 Running K-Means clustering..."):
                            cluster_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                            cluster_labels = cluster_model.fit_predict(scaled_data)
                    elif algorithm == "DBSCAN":
                        with st.spinner("🔄 Running DBSCAN clustering..."):
                            cluster_model = DBSCAN(eps=eps, min_samples=min_samples)
                            cluster_labels = cluster_model.fit_predict(scaled_data)
                    else:  # Hierarchical
                        with st.spinner("🔄 Running Hierarchical clustering..."):
                            cluster_model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
                            cluster_labels = cluster_model.fit_predict(scaled_data)
                    
                    # Calculate clustering metrics (only if we have more than one cluster)
                    unique_labels = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
                    
                    if unique_labels > 1:
                        # Filter out noise points for DBSCAN
                        valid_mask = cluster_labels != -1
                        if valid_mask.any():
                            silhouette_avg = silhouette_score(scaled_data[valid_mask], cluster_labels[valid_mask])
                            davies_bouldin_avg = davies_bouldin_score(scaled_data[valid_mask], cluster_labels[valid_mask])
                        else:
                            silhouette_avg = 0.0
                            davies_bouldin_avg = 0.0
                    else:
                        silhouette_avg = 0.0
                        davies_bouldin_avg = 0.0
                    
                    # Add cluster labels to filtered data
                    clustered_data = data.loc[clustering_data.index].copy()
                    clustered_data['Cluster'] = cluster_labels
                    
                    # Store results in session state
                    st.session_state.clustered_data = clustered_data
                    st.session_state.cluster_model = cluster_model
                    st.session_state.scaler = scaler
                    st.session_state.selected_features = selected_features
                    st.session_state.silhouette_score = silhouette_avg
                    st.session_state.davies_bouldin_score = davies_bouldin_avg
                    st.session_state.algorithm = algorithm
                    
                    # Display appropriate success message
                    if algorithm == "DBSCAN":
                        noise_count = sum(cluster_labels == -1)
                        st.success(f"✅ {algorithm} clustering completed! Found {unique_labels} clusters, {noise_count} noise points. Silhouette Score: {silhouette_avg:.3f}, Davies-Bouldin Index: {davies_bouldin_avg:.3f}")
                    else:
                        st.success(f"✅ {algorithm} clustering completed! Silhouette Score: {silhouette_avg:.3f}, Davies-Bouldin Index: {davies_bouldin_avg:.3f}")
                
                # Display clustering results
                if st.session_state.clustered_data is not None:
                    clustered_data = st.session_state.clustered_data
                    kmeans = st.session_state.cluster_model
                    
                    # Cluster overview
                    st.subheader("📊 Clustering Results")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Silhouette Score", f"{st.session_state.silhouette_score:.3f}")
                        st.caption("Higher values (closer to 1) indicate better cluster separation")
                    
                    with col2:
                        st.metric("Davies-Bouldin Index", f"{st.session_state.davies_bouldin_score:.3f}")
                        st.caption("Lower values indicate better clustering")
                    
                    with col3:
                        cluster_counts = clustered_data['Cluster'].value_counts().sort_index()
                        st.metric("Largest Cluster Size", cluster_counts.max())
                    
                    # Cluster distribution
                    st.subheader("🥧 Cluster Distribution")
                    fig = px.pie(
                        values=cluster_counts.values,
                        names=[f"Cluster {i}" for i in cluster_counts.index],
                        title="Customer Distribution Across Clusters"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Cluster centroids (for K-Means only, otherwise show cluster means)
                    st.subheader("🎯 Cluster Centers")
                    cluster_model = st.session_state.cluster_model
                    selected_features = st.session_state.selected_features
                    
                    if hasattr(cluster_model, 'cluster_centers_'):
                        # K-Means has centroids
                        centroids = cluster_model.cluster_centers_
                        scaler = st.session_state.scaler
                        centroids_original = scaler.inverse_transform(centroids)
                        centroids_original_df = pd.DataFrame(
                            centroids_original,
                            columns=selected_features,
                            index=[f"Cluster {i}" for i in range(len(centroids))]
                        )
                        st.dataframe(centroids_original_df.round(2), use_container_width=True)
                    else:
                        # Calculate cluster means for other algorithms
                        cluster_means = clustered_data.groupby('Cluster')[selected_features].mean()
                        cluster_means.index = [f"Cluster {i}" if i != -1 else "Noise" for i in cluster_means.index]
                        st.dataframe(cluster_means.round(2), use_container_width=True)
                    
                    # Cluster visualization
                    st.subheader("🎨 Cluster Visualization")
                    
                    if len(selected_features) >= 2:
                        # Create scatter plot with first two features
                        feature_x = selected_features[0]
                        feature_y = selected_features[1]
                        
                        fig = px.scatter(
                            clustered_data,
                            x=feature_x,
                            y=feature_y,
                            color='Cluster',
                            title=f"Customer Segments: {feature_x} vs {feature_y}",
                            color_discrete_sequence=px.colors.qualitative.Set3,
                            hover_data=selected_features
                        )
                        
                        # Add centroids to the plot (if available)
                        if hasattr(cluster_model, 'cluster_centers_'):
                            centroids_plot = centroids_original_df.reset_index()
                            fig.add_scatter(
                                x=centroids_plot[feature_x],
                                y=centroids_plot[feature_y],
                                mode='markers',
                                marker=dict(
                                    color='red',
                                    size=15,
                                    symbol='x',
                                    line=dict(width=2, color='darkred')
                                ),
                                name='Centroids',
                                showlegend=True
                            )
                        
                        fig.update_layout(height=600)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # 3D visualization if 3 or more features
                    if len(selected_features) >= 3:
                        st.subheader("🌐 3D Cluster Visualization")
                        fig = px.scatter_3d(
                            clustered_data,
                            x=selected_features[0],
                            y=selected_features[1],
                            z=selected_features[2],
                            color='Cluster',
                            title="3D Customer Segments",
                            color_discrete_sequence=px.colors.qualitative.Set3
                        )
                        fig.update_layout(height=600)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Cluster insights
                    st.subheader("💡 Cluster Insights")
                    
                    unique_clusters = sorted(clustered_data['Cluster'].unique())
                    for cluster_id in unique_clusters:
                        cluster_data = clustered_data[clustered_data['Cluster'] == cluster_id]
                        cluster_label = f"Noise" if cluster_id == -1 else f"Cluster {cluster_id}"
                        
                        with st.expander(f"🏷️ {cluster_label} - {len(cluster_data)} customers ({len(cluster_data)/len(clustered_data)*100:.1f}%)"):
                            
                            # Cluster statistics
                            cluster_stats = cluster_data[selected_features].describe()
                            st.dataframe(cluster_stats, use_container_width=True)
                            
                            # Generate insights
                            insights = []
                            for feature in selected_features:
                                cluster_mean = cluster_data[feature].mean()
                                overall_mean = clustered_data[feature].mean()
                                
                                if cluster_mean > overall_mean * 1.1:
                                    insights.append(f"📈 **High {feature}**: {cluster_mean:.2f} (vs avg {overall_mean:.2f})")
                                elif cluster_mean < overall_mean * 0.9:
                                    insights.append(f"📉 **Low {feature}**: {cluster_mean:.2f} (vs avg {overall_mean:.2f})")
                                else:
                                    insights.append(f"📊 **Average {feature}**: {cluster_mean:.2f}")
                            
                            # Display insights
                            if insights:
                                st.markdown("**Key Characteristics:**")
                                for insight in insights:
                                    st.markdown(f"- {insight}")
                            
                            # Suggested segment name
                            if len(selected_features) >= 2:
                                feature1_mean = cluster_data[selected_features[0]].mean()
                                feature2_mean = cluster_data[selected_features[1]].mean()
                                overall1_mean = clustered_data[selected_features[0]].mean()
                                overall2_mean = clustered_data[selected_features[1]].mean()
                                
                                segment_name = "Average Customers"
                                if feature1_mean > overall1_mean * 1.1 and feature2_mean > overall2_mean * 1.1:
                                    segment_name = f"High-Value Customers"
                                elif feature1_mean < overall1_mean * 0.9 and feature2_mean < overall2_mean * 0.9:
                                    segment_name = f"Budget-Conscious Customers"
                                elif feature1_mean > overall1_mean * 1.1:
                                    segment_name = f"High-{selected_features[0]} Customers"
                                elif feature2_mean > overall2_mean * 1.1:
                                    segment_name = f"High-{selected_features[1]} Customers"
                                
                                st.markdown(f"**💼 Suggested Segment Name:** *{segment_name}*")
                    
                    # Clustered data table
                    st.subheader("📋 Clustered Data")
                    st.dataframe(clustered_data, use_container_width=True)
                    
                    # Download section
                    st.subheader("💾 Download Results")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Download clustered data
                        csv_data = clustered_data.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Clustered Data (CSV)",
                            data=csv_data,
                            file_name=f"customer_segments_{n_clusters}clusters.csv",
                            mime="text/csv",
                            help="Download the original data with cluster assignments"
                        )
                    
                    with col2:
                        # Download cluster summary
                        summary_data = []
                        for cluster_id in range(n_clusters):
                            cluster_data = clustered_data[clustered_data['Cluster'] == cluster_id]
                            row = {'Cluster': cluster_id, 'Size': len(cluster_data), 'Percentage': len(cluster_data)/len(clustered_data)*100}
                            
                            for feature in selected_features:
                                row[f'{feature}_mean'] = cluster_data[feature].mean()
                                row[f'{feature}_std'] = cluster_data[feature].std()
                            
                            summary_data.append(row)
                        
                        summary_df = pd.DataFrame(summary_data)
                        csv_summary = summary_df.to_csv(index=False)
                        
                        st.download_button(
                            label="📊 Download Cluster Summary (CSV)",
                            data=csv_summary,
                            file_name=f"cluster_summary_{n_clusters}clusters.csv",
                            mime="text/csv",
                            help="Download cluster statistics and centroids"
                        )
            else:
                st.warning("⚠️ Please select at least 2 features for clustering.")
        else:
            st.warning("⚠️ Need at least 2 numeric columns for clustering analysis.")
    
    else:
        # Welcome message when no data is uploaded
        st.info("👆 Please upload a CSV file to begin your customer segmentation analysis.")
        
        # Example of expected data format
        st.subheader("📋 Expected Data Format")
        st.markdown("""
        Your CSV file should contain customer data with numeric columns such as:
        - **Age**: Customer age
        - **Annual Income**: Yearly income in currency units
        - **Spending Score**: Score from 1-100 based on customer behavior
        - **Purchase Amount**: Average purchase amount
        - **Visit Frequency**: Number of visits per month
        
        **Example:**
        """)
        
        example_data = pd.DataFrame({
            'CustomerID': [1, 2, 3, 4, 5],
            'Age': [25, 35, 45, 30, 28],
            'Annual_Income': [40000, 60000, 80000, 55000, 45000],
            'Spending_Score': [60, 40, 85, 70, 55],
            'Purchase_Amount': [200, 150, 300, 250, 180]
        })
        
        st.dataframe(example_data, use_container_width=True)

if __name__ == "__main__":
    main()
