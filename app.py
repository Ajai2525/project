import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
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
    st.title("🎯 Customer Segmentation with K-Means Clustering")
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
            st.header("🎯 K-Means Clustering")
            
            # Sidebar controls for clustering
            with st.sidebar:
                st.subheader("2. Clustering Settings")
                
                # Feature selection
                selected_features = st.multiselect(
                    "Select features for clustering:",
                    numeric_cols.tolist(),
                    default=numeric_cols.tolist()[:min(3, len(numeric_cols))],
                    help="Choose the numeric features to use for customer segmentation"
                )
                
                # Number of clusters
                n_clusters = st.slider(
                    "Number of clusters (k):",
                    min_value=2,
                    max_value=10,
                    value=3,
                    help="Select the number of customer segments to create"
                )
                
                # Clustering button
                run_clustering = st.button("🚀 Run Clustering", type="primary")
            
            if len(selected_features) >= 2:
                if run_clustering:
                    # Prepare data for clustering
                    clustering_data = data[selected_features].copy()
                    
                    # Handle missing values
                    if clustering_data.isnull().sum().sum() > 0:
                        st.warning("⚠️ Missing values detected. Filling with median values.")
                        clustering_data = clustering_data.fillna(clustering_data.median())
                    
                    # Standardize features
                    scaler = StandardScaler()
                    scaled_data = scaler.fit_transform(clustering_data)
                    
                    # Apply K-Means clustering
                    with st.spinner("🔄 Running K-Means clustering..."):
                        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                        cluster_labels = kmeans.fit_predict(scaled_data)
                        
                        # Calculate silhouette score
                        silhouette_avg = silhouette_score(scaled_data, cluster_labels)
                        
                        # Add cluster labels to original data
                        clustered_data = data.copy()
                        clustered_data['Cluster'] = cluster_labels
                        
                        # Store results in session state
                        st.session_state.clustered_data = clustered_data
                        st.session_state.cluster_model = kmeans
                        st.session_state.scaler = scaler
                        st.session_state.selected_features = selected_features
                        st.session_state.silhouette_score = silhouette_avg
                    
                    st.success(f"✅ Clustering completed! Silhouette Score: {silhouette_avg:.3f}")
                
                # Display clustering results
                if st.session_state.clustered_data is not None:
                    clustered_data = st.session_state.clustered_data
                    kmeans = st.session_state.cluster_model
                    
                    # Cluster overview
                    st.subheader("📊 Clustering Results")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Silhouette Score", f"{st.session_state.silhouette_score:.3f}")
                        st.caption("Higher values (closer to 1) indicate better cluster separation")
                    
                    with col2:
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
                    
                    # Cluster centroids
                    st.subheader("🎯 Cluster Centroids")
                    centroids = kmeans.cluster_centers_
                    centroids_df = pd.DataFrame(
                        centroids,
                        columns=selected_features,
                        index=[f"Cluster {i}" for i in range(n_clusters)]
                    )
                    
                    # Inverse transform centroids to original scale
                    scaler = st.session_state.scaler
                    centroids_original = scaler.inverse_transform(centroids)
                    centroids_original_df = pd.DataFrame(
                        centroids_original,
                        columns=selected_features,
                        index=[f"Cluster {i}" for i in range(n_clusters)]
                    )
                    
                    st.dataframe(centroids_original_df.round(2), use_container_width=True)
                    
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
                        
                        # Add centroids to the plot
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
                    
                    for cluster_id in range(n_clusters):
                        cluster_data = clustered_data[clustered_data['Cluster'] == cluster_id]
                        
                        with st.expander(f"🏷️ Cluster {cluster_id} - {len(cluster_data)} customers ({len(cluster_data)/len(clustered_data)*100:.1f}%)"):
                            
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
