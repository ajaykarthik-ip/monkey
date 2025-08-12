import streamlit as st
import joblib
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Monkey Activity Classifier",
    page_icon="🐒",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0 1rem 0;
        background: linear-gradient(90deg, #ff6b6b, #4ecdc4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3rem;
        font-weight: bold;
        margin-bottom: 0;
    }
    
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
        padding: 0 2rem;
    }
    
    .input-container {
        background: #f8f9fa;
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .input-group {
        margin-bottom: 1rem;
    }
    
    .section-header {
        color: #2c3e50;
        font-size: 1.3rem;
        font-weight: 600;
        margin: 1.5rem 0 1rem 0;
        border-bottom: 2px solid #e74c3c;
        padding-bottom: 0.5rem;
    }
    
    .predict-button {
        display: flex;
        justify-content: center;
        margin: 2rem 0;
    }
    
    .result-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        font-size: 1.3rem;
        font-weight: bold;
        margin: 1.5rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .info-box {
        background: #e8f4fd;
        border-left: 4px solid #2196f3;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    /* Hide Streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Load model and label encoder
@st.cache_resource
def load_models():
    try:
        model = joblib.load("monkey_activity_model.pkl")
        label_encoder = joblib.load("activity_label_encoder.pkl")
        return model, label_encoder
    except FileNotFoundError:
        st.error("⚠️ Model files not found. Please ensure 'monkey_activity_model.pkl' and 'activity_label_encoder.pkl' are in the same directory.")
        return None, None

model, label_encoder = load_models()

# Header
st.markdown('<h1 class="main-header">🐒 Monkey Activity Classifier</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Advanced iPPG-based activity level prediction system</p>', unsafe_allow_html=True)

if model is not None and label_encoder is not None:
    # Information box
    st.markdown("""
    <div class="info-box">
        <strong>📊 How it works:</strong> This AI model analyzes RGB color intensities and heart rate data 
        from imaging photoplethysmography (iPPG) to predict monkey activity levels with high accuracy.
    </div>
    """, unsafe_allow_html=True)

    # Create two columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="section-header">🎨 Color Intensities</div>', unsafe_allow_html=True)
        red_intensity = st.number_input(
            "Red Intensity",
            min_value=0.0,
            step=0.01,
            help="Red channel intensity from camera feed"
        )
        green_intensity = st.number_input(
            "Green Intensity",
            min_value=0.0,
            step=0.01,
            help="Green channel intensity from camera feed"
        )
        blue_intensity = st.number_input(
            "Blue Intensity",
            min_value=0.0,
            step=0.01,
            help="Blue channel intensity from camera feed"
        )

    with col2:
        st.markdown('<div class="section-header">❤️ Heart Rate Data</div>', unsafe_allow_html=True)
        ippg_signal = st.number_input(
            "iPPG Signal",
            min_value=0.0,
            step=0.000001,
            format="%.6f",
            help="Processed iPPG signal amplitude"
        )
        pulse_rate_ippg = st.number_input(
            "Pulse Rate iPPG (BPM)",
            min_value=0.0,
            step=0.1,
            help="Heart rate derived from iPPG signal"
        )
        pulse_rate_ref = st.number_input(
            "Pulse Rate Reference (BPM)",
            min_value=0.0,
            step=0.1,
            help="Reference heart rate measurement"
        )

    # Predict button with custom styling
    st.markdown('<div class="predict-button">', unsafe_allow_html=True)
    predict_clicked = st.button(
        "🔍 Predict Activity Level",
        type="primary",
        use_container_width=False
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # Prediction logic
    if predict_clicked:
        # Validate inputs
        if all([red_intensity >= 0, green_intensity >= 0, blue_intensity >= 0,
                ippg_signal >= 0, pulse_rate_ippg >= 0, pulse_rate_ref >= 0]):
            
            with st.spinner('🤖 Analyzing data...'):
                features = np.array([[red_intensity, green_intensity, blue_intensity,
                                      ippg_signal, pulse_rate_ippg, pulse_rate_ref]])
                
                prediction = model.predict(features)
                predicted_label = label_encoder.inverse_transform(prediction)[0]
                
                # Display result with custom styling
                st.markdown(f"""
                <div class="result-container">
                    🎯 Predicted Activity Level<br>
                    <span style="font-size: 2rem; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);">
                        {predicted_label.upper()}
                    </span>
                </div>
                """, unsafe_allow_html=True)
                
                # Additional info based on prediction
                activity_info = {
                    "low": "🧘 The monkey appears to be in a resting or calm state with minimal physical activity.",
                    "medium": "🚶 The monkey shows moderate activity levels with some movement or engagement.",
                    "high": "🏃 The monkey is highly active, possibly engaging in vigorous movement or play."
                }
                
                if predicted_label.lower() in activity_info:
                    st.info(activity_info[predicted_label.lower()])
        else:
            st.error("❌ Please ensure all values are non-negative numbers.")

    # Footer information
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        <p>🔬 <strong>Research Application:</strong> This tool is designed for scientific research and monitoring purposes.</p>
        <p>💡 <strong>Tip:</strong> For best results, ensure your input values are from a properly calibrated iPPG system.</p>
    </div>
    """, unsafe_allow_html=True)

else:
    st.error("Unable to load the required model files. Please check your setup.")