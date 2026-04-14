import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.feature_selection import RFE
import joblib
import os

# Page config
st.set_page_config(
    page_title="Breast Cancer Detection System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
    }
    .prediction-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 2rem;
        border-radius: 1rem;
        color: white;
        text-align: center;
    }
    .prediction-box.malignant {
        background: linear-gradient(135deg, #eb3349 0%, #f45c5c 100%);
    }
    .stMetric > div > div > div {
        font-size: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_and_train_model():
    """Load dataset and train model"""
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Feature selection using RFE
    rf_base = RandomForestClassifier(n_estimators=100, random_state=42)
    rfe = RFE(estimator=rf_base, n_features_to_select=15)
    X_train_selected = rfe.fit_transform(X_train_scaled, y_train)
    X_test_selected = rfe.transform(X_test_scaled)
    
    selected_features = X.columns[rfe.support_].tolist()
    
    # Train final model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        random_state=42
    )
    model.fit(X_train_selected, y_train)
    
    # Cross-validation scores
    cv_scores = cross_val_score(model, X_train_selected, y_train, cv=5)
    
    # Predictions
    y_pred = model.predict(X_test_selected)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    return {
        'model': model,
        'scaler': scaler,
        'rfe': rfe,
        'X': X,
        'y': y,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'selected_features': selected_features,
        'cv_scores': cv_scores,
        'feature_names': data.feature_names,
        'target_names': data.target_names
    }

def main():
    # Header
    st.markdown('<h1 class="main-header">🔬 Breast Cancer Detection System</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model
    with st.spinner("Loading model..."):
        model_data = load_and_train_model()
    
    # Sidebar navigation
    st.sidebar.title("📋 Navigation")
    page = st.sidebar.radio("Go to:", [
        "🏠 Home",
        "📊 Model Performance", 
        "🔍 Feature Analysis",
        "🧪 Make Prediction",
        "📈 Dataset Insights"
    ])
    
    if page == "🏠 Home":
        show_home(model_data)
    elif page == "📊 Model Performance":
        show_performance(model_data)
    elif page == "🔍 Feature Analysis":
        show_feature_analysis(model_data)
    elif page == "🧪 Make Prediction":
        show_prediction(model_data)
    elif page == "📈 Dataset Insights":
        show_dataset_insights(model_data)

def show_home(model_data):
    st.markdown("## About This System")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 🎯 Purpose
        This system uses **Machine Learning** to classify breast tumors as 
        **Benign (Non-cancerous)** or **Malignant (Cancerous)** based on 
        digitized cell nucleus features.
        
        ### 🧠 Technology
        - **Algorithm**: Random Forest Classifier
        - **Feature Selection**: Recursive Feature Elimination (RFE)
        - **Dataset**: Wisconsin Breast Cancer Dataset (569 samples)
        - **Features Reduced**: 30 → 15 (50% reduction)
        
        ### 📊 Key Results
        - **Accuracy**: 95%+ on test set
        - **Cross-validation**: 5-fold CV for robustness
        - **Features**: Selected top 15 most predictive features
        """)
    
    with col2:
        st.markdown("### 🏆 Model Quick Stats")
        
        accuracy = accuracy_score(model_data['y_test'], model_data['y_pred'])
        
        st.metric("Accuracy", f"{accuracy*100:.1f}%")
        st.metric("CV Mean Score", f"{model_data['cv_scores'].mean()*100:.1f}%")
        st.metric("Features Used", f"15 / 30")
        st.metric("Training Samples", len(model_data['y_train']))
        st.metric("Test Samples", len(model_data['y_test']))
    
    st.markdown("---")
    st.info("👆 Use the sidebar to explore model performance, analyze features, or make predictions!")

def show_performance(model_data):
    st.markdown("## 📊 Model Performance Analysis")
    
    y_test = model_data['y_test']
    y_pred = model_data['y_pred']
    y_prob = model_data['y_prob']
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    accuracy = accuracy_score(y_test, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp)
    
    with col1:
        st.metric("Accuracy", f"{accuracy*100:.1f}%")
    with col2:
        st.metric("Sensitivity", f"{sensitivity*100:.1f}%")
    with col3:
        st.metric("Specificity", f"{specificity*100:.1f}%")
    with col4:
        st.metric("Precision", f"{precision*100:.1f}%")
    
    st.markdown("---")
    
    # Charts row
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📉 Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Predicted Benign', 'Predicted Malignant'],
            y=['Actual Benign', 'Actual Malignant'],
            text=[[f'TN: {tn}', f'FP: {fp}'], [f'FN: {fn}', f'TP: {tp}']],
            texttemplate="%{text}",
            textfont={"size": 16},
            colorscale='Blues',
            showscale=False
        ))
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📈 ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f'ROC (AUC = {roc_auc:.3f})', 
                                  line=dict(color='#FF4B4B', width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name='Random', 
                                  line=dict(color='gray', dash='dash')))
        fig.update_layout(
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            height=400,
            showlegend=True
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Cross-validation scores
    st.markdown("### 🔄 Cross-Validation Scores")
    cv_df = pd.DataFrame({
        'Fold': range(1, 6),
        'Score': model_data['cv_scores']
    })
    
    col1, col2 = st.columns([2, 1])
    with col1:
        fig = px.bar(cv_df, x='Fold', y='Score', 
                     title='5-Fold Cross-Validation Results',
                     color='Score', color_continuous_scale='Viridis')
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.metric("Mean CV Score", f"{model_data['cv_scores'].mean()*100:.1f}%")
        st.metric("Std Deviation", f"{model_data['cv_scores'].std()*100:.1f}%")
    
    # Classification report
    st.markdown("### 📋 Detailed Classification Report")
    report = classification_report(y_test, y_pred, target_names=['Benign', 'Malignant'], output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)

def show_feature_analysis(model_data):
    st.markdown("## 🔍 Feature Analysis")
    
    # Feature importance
    selected_features = model_data['selected_features']
    model = model_data['model']
    
    importance_df = pd.DataFrame({
        'Feature': selected_features,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Feature Importance (Top 15)")
        fig = px.bar(importance_df, x='Importance', y='Feature',
                     orientation='h', color='Importance',
                     color_continuous_scale='Inferno')
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 🎯 Selected Features")
        st.info(f"**Feature Reduction**: 30 → 15 features (50% reduction)")
        st.markdown("**Selected Features:**")
        for i, feat in enumerate(selected_features, 1):
            st.markdown(f"{i}. **{feat}**")
    
    st.markdown("---")
    
    # Feature correlation
    st.markdown("### 🔗 Feature Correlation Heatmap (Selected Features)")
    X_selected = model_data['X'][selected_features]
    corr_matrix = X_selected.corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, ax=ax, square=True)
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("---")
    
    # Feature comparison
    st.markdown("### 📐 Feature Comparison: All vs Selected")
    
    all_features = model_data['feature_names']
    selected_set = set(selected_features)
    
    comparison_df = pd.DataFrame({
        'Feature': all_features,
        'Status': ['Selected ✓' if f in selected_set else 'Not Selected' for f in all_features]
    })
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Features", len(all_features))
    with col2:
        st.metric("Selected Features", len(selected_features))

def show_prediction(model_data):
    st.markdown("## 🧪 Make a Prediction")
    st.markdown("Enter cell nucleus measurements to predict tumor type.")
    
    selected_features = model_data['selected_features']
    X = model_data['X']
    
    # Input mode selection
    input_mode = st.radio("Input Method:", ["📋 Sliders (Quick)", "📝 Manual Entry"], 
                          horizontal=True)
    
    if input_mode == "📋 Sliders (Quick)":
        st.markdown("### Adjust Feature Values")
        
        # Create 3 columns for sliders
        cols = st.columns(3)
        user_input = {}
        
        for i, feature in enumerate(selected_features):
            col_idx = i % 3
            min_val = float(X[feature].min())
            max_val = float(X[feature].max())
            mean_val = float(X[feature].mean())
            
            with cols[col_idx]:
                user_input[feature] = st.slider(
                    feature.replace('_', ' ').title(),
                    min_value=min_val,
                    max_value=max_val,
                    value=mean_val,
                    format="%.3f"
                )
    
    else:
        st.markdown("### Enter Values Manually")
        user_input = {}
        cols = st.columns(3)
        
        for i, feature in enumerate(selected_features):
            col_idx = i % 3
            mean_val = float(X[feature].mean())
            
            with cols[col_idx]:
                user_input[feature] = st.number_input(
                    feature.replace('_', ' ').title(),
                    value=mean_val,
                    format="%.4f"
                )
    
    # Predict button
    st.markdown("---")
    
    if st.button("🔍 Predict", type="primary", use_container_width=True):
        # Prepare input
        input_df = pd.DataFrame([user_input])
        
        # Scale and select features
        input_scaled = model_data['scaler'].transform(
            pd.DataFrame([user_input.values()], columns=model_data['X'].columns[:len(user_input)])
        )
        
        # Get proper order of features
        input_array = np.zeros((1, 30))
        all_features = list(model_data['feature_names'])
        for feat in selected_features:
            idx = all_features.index(feat)
            input_array[0, idx] = user_input[feat]
        
        input_scaled_full = model_data['scaler'].transform(input_array)
        input_selected = model_data['rfe'].transform(input_scaled_full)
        
        # Predict
        prediction = model_data['model'].predict(input_selected)[0]
        probability = model_data['model'].predict_proba(input_selected)[0]
        
        # Display results
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if prediction == 1:  # Benign
                st.markdown("""
                <div class="prediction-box">
                    <h2>✅ BENIGN TUMOR</h2>
                    <p style="font-size: 1.2rem;">Non-cancerous growth detected</p>
                </div>
                """, unsafe_allow_html=True)
            else:  # Malignant
                st.markdown("""
                <div class="prediction-box malignant">
                    <h2>⚠️ MALIGNANT TUMOR</h2>
                    <p style="font-size: 1.2rem;">Cancerous growth detected - Further examination recommended</p>
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("### 📊 Confidence Scores")
            st.metric("Benign Probability", f"{probability[1]*100:.1f}%")
            st.metric("Malignant Probability", f"{probability[0]*100:.1f}%")
        
        # Probability gauge
        st.markdown("### 🎯 Prediction Confidence Gauge")
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability[1]*100,
            title={'text': "Benign Probability (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#2ecc71" if prediction == 1 else "#e74c3c"},
                'steps': [
                    {'range': [0, 33], 'color': "#ffcccc"},
                    {'range': [33, 66], 'color': "#ffffcc"},
                    {'range': [66, 100], 'color': "#ccffcc"}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': 50
                }
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
        
        st.warning("⚠️ **Disclaimer**: This system is for educational purposes only. Always consult medical professionals for actual diagnosis.")

def show_dataset_insights(model_data):
    st.markdown("## 📈 Dataset Insights")
    
    X = model_data['X']
    y = model_data['y']
    selected_features = model_data['selected_features']
    
    # Dataset stats
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Samples", len(y))
    with col2:
        st.metric("Benign Cases", sum(y == 1))
    with col3:
        st.metric("Malignant Cases", sum(y == 0))
    with col4:
        st.metric("Features", X.shape[1])
    
    st.markdown("---")
    
    # Class distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🥧 Class Distribution")
        fig = px.pie(values=[sum(y == 0), sum(y == 1)], 
                     names=['Malignant', 'Benign'],
                     title='Tumor Class Distribution',
                     color_discrete_sequence=['#FF4B4B', '#2ECC71'])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Feature Statistics")
        stats_df = X[selected_features].describe().T
        st.dataframe(stats_df.style.format("{:.3f}"), use_container_width=True)
    
    st.markdown("---")
    
    # Feature distributions
    st.markdown("### 📉 Feature Distributions by Class")
    
    selected_feature = st.selectbox("Select Feature:", selected_features)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    X_with_target = X.copy()
    X_with_target['target'] = y
    
    for target, color, label in [(0, '#FF4B4B', 'Malignant'), (1, '#2ECC71', 'Benign')]:
        subset = X_with_target[X_with_target['target'] == target]
        ax.hist(subset[selected_feature], bins=30, alpha=0.6, color=color, label=label)
    
    ax.set_xlabel(selected_feature.replace('_', ' ').title())
    ax.set_ylabel('Frequency')
    ax.legend()
    ax.set_title(f'Distribution of {selected_feature.replace("_", " ").title()}')
    st.pyplot(fig)
    
    # Pairplot for top features
    st.markdown("### 🔬 Feature Pairplot (Top 4 Features)")
    st.info("This may take a moment to load...")
    
    top_4_features = selected_features[:4]
    pairplot_data = X[top_4_features].copy()
    pairplot_data['Diagnosis'] = y.map({0: 'Malignant', 1: 'Benign'})
    
    fig = sns.pairplot(pairplot_data, hue='Diagnosis', 
                       palette={'Malignant': '#FF4B4B', 'Benign': '#2ECC71'},
                       height=2.5)
    st.pyplot(fig)

if __name__ == "__main__":
    main()

