import os
import re
import json
import base64
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

st.set_page_config(
    page_title="Fake Social Media Account Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #64748b;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        text-align: center;
    }
    .metric-card h4 {
        margin: 0;
        color: #64748b;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-card p {
        margin: 0.35rem 0 0 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #0f172a;
    }
    .verdict-fake {
        background-color: #fef2f2;
        border-left: 5px solid #ef4444;
        padding: 1.2rem;
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.08);
        margin-bottom: 1rem;
    }
    .verdict-genuine {
        background-color: #f0fdf4;
        border-left: 5px solid #22c55e;
        padding: 1.2rem;
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(34, 197, 94, 0.08);
        margin-bottom: 1rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.8rem;
        font-weight: 600;
        border-radius: 6px;
        background-color: #fee2e2;
        color: #991b1b;
        margin-bottom: 0.4rem;
    }
    .safe-badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.8rem;
        font-weight: 600;
        border-radius: 6px;
        background-color: #dcfce7;
        color: #166534;
        margin-bottom: 0.4rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    tabular_model_path = os.path.join(PROJECT_ROOT, 'models', 'tabular_ann.keras')
    scaler_path = os.path.join(PROJECT_ROOT, 'models', 'tabular_scaler.pkl')
    features_path = os.path.join(PROJECT_ROOT, 'models', 'feature_order.json')
    
    ann_model = tf.keras.models.load_model(tabular_model_path)
    scaler = joblib.load(scaler_path)
    with open(features_path, 'r') as f:
        feature_order = json.load(f)
        
    return ann_model, scaler, feature_order

def load_embedded_image(image_path):
    """
    Reads an image file and converts it into a base64 Data URI string.
    This embeds raw image bytes directly into the page, bypassing
    Streamlit media URL delivery issues.
    """
    if os.path.exists(image_path):
        with open(image_path, "rb") as f:
            b64_data = base64.b64encode(f.read()).decode("utf-8")
        return f"data:image/png;base64,{b64_data}"
    return None

def extract_and_engineer_features(
    username, fullname, bio, profile_pic, external_url, private,
    posts, followers, following
):
    """
    Computes all 14 features exactly as defined in the training pipeline:
    - nums_len_username: digits / len(username)
    - fullname_words: count of words in full name
    - nums_len_fullname: digits / len(fullname)
    - name_eq_username: 1 if cleaned name == cleaned username else 0
    - description_length: length of bio text
    - following_over_followers: following / (followers + 1)
    - is_empty_bio: 1 if bio length == 0 else 0
    - username_digits_high: 1 if nums_len_username > 0.3 else 0
    """
    u = str(username).strip() if username is not None else ""
    fn = str(fullname).strip() if fullname is not None else ""
    b = str(bio) if bio is not None else ""
    
    u_digits = sum(1 for c in u if c.isdigit())
    nums_len_username = (u_digits / len(u)) if len(u) > 0 else 0.0
    
    fn_digits = sum(1 for c in fn if c.isdigit())
    nums_len_fullname = (fn_digits / len(fn)) if len(fn) > 0 else 0.0
    
    fullname_words = len(fn.split()) if fn else 0
    
    clean_u = re.sub(r'[\s._\-]', '', u.lower())
    clean_fn = re.sub(r'[\s._\-]', '', fn.lower())
    name_eq_username = 1 if (clean_u and clean_u == clean_fn) else 0
    
    desc_len = len(b)
    posts_val = float(posts)
    followers_val = float(followers)
    following_val = float(following)
    
    following_over_followers = following_val / (followers_val + 1.0)
    is_empty_bio = 1 if desc_len == 0 else 0
    username_digits_high = 1 if nums_len_username > 0.3 else 0
    
    return {
        'profile_pic': int(profile_pic),
        'nums_len_username': float(nums_len_username),
        'fullname_words': int(fullname_words),
        'nums_len_fullname': float(nums_len_fullname),
        'name_eq_username': int(name_eq_username),
        'description_length': int(desc_len),
        'external_url': int(external_url),
        'private': int(private),
        'posts': posts_val,
        'followers': followers_val,
        'following': following_val,
        'following_over_followers': float(following_over_followers),
        'is_empty_bio': int(is_empty_bio),
        'username_digits_high': int(username_digits_high)
    }

def preprocess_and_predict(features_dict, ann_model, scaler, feature_order):
    """
    Preprocesses tabular features:
    1. log1p transformation on posts, followers, following, following_over_followers
    2. Column alignment to feature_order
    3. StandardScaler transformation
    4. ANN probability prediction
    """
    df = pd.DataFrame([features_dict])[feature_order]
    df_transformed = df.copy()
    
    log_cols = ['posts', 'followers', 'following', 'following_over_followers']
    for col in log_cols:
        if col in df_transformed.columns:
            df_transformed[col] = np.log1p(df_transformed[col].astype(float))
            
    scaled = scaler.transform(df_transformed.values)
    fake_prob = float(ann_model.predict(scaled, verbose=0)[0][0])
    return fake_prob, df

def main():
    try:
        ann_model, scaler, feature_order = load_artifacts()
    except Exception as e:
        st.error(f"Error loading model artifacts from {PROJECT_ROOT}: {e}")
        st.info("Ensure models/tabular_ann.keras, models/tabular_scaler.pkl, and models/feature_order.json exist.")
        return

    st.markdown('<div class="main-title">🛡️ Fake Social Media Account Detector</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Automated deep learning tabular classifier to detect bot, spam, and fraudulent social media accounts.</div>', unsafe_allow_html=True)

    tab_analyze, tab_performance = st.tabs([
        "🔍 Analyze Account",
        "📊 Model Results"
    ])

    with tab_analyze:
        st.markdown("##### Quick Fill Presets")
        col_p1, col_p2, col_p3 = st.columns([1.5, 1.5, 1.5])
        
        if 'form_username' not in st.session_state:
            st.session_state.form_username = "nature_explorer"
            st.session_state.form_fullname = "Alex Rivers"
            st.session_state.form_bio = "Landscape photographer exploring national parks. Prints and guides linked below."
            st.session_state.form_profile_pic = "Yes"
            st.session_state.form_private = "Public"
            st.session_state.form_ext_url = "Yes"
            st.session_state.form_posts = 184
            st.session_state.form_followers = 1250
            st.session_state.form_following = 380

        with col_p1:
            if st.button("✅ Sample Genuine Account", use_container_width=True):
                st.session_state.form_username = "nature_explorer"
                st.session_state.form_fullname = "Alex Rivers"
                st.session_state.form_bio = "Landscape photographer exploring national parks. Prints and guides linked below."
                st.session_state.form_profile_pic = "Yes"
                st.session_state.form_private = "Public"
                st.session_state.form_ext_url = "Yes"
                st.session_state.form_posts = 184
                st.session_state.form_followers = 1250
                st.session_state.form_following = 380
                st.rerun()

        with col_p2:
            if st.button("⚠️ Sample Fake Account", use_container_width=True):
                st.session_state.form_username = "sarah_crypto_98412"
                st.session_state.form_fullname = "sarah crypto 98412"
                st.session_state.form_bio = ""
                st.session_state.form_profile_pic = "No"
                st.session_state.form_private = "Private"
                st.session_state.form_ext_url = "No"
                st.session_state.form_posts = 0
                st.session_state.form_followers = 14
                st.session_state.form_following = 4120
                st.rerun()

        with col_p3:
            if st.button("🔄 Reset Form", use_container_width=True):
                st.session_state.form_username = ""
                st.session_state.form_fullname = ""
                st.session_state.form_bio = ""
                st.session_state.form_profile_pic = "Yes"
                st.session_state.form_private = "Public"
                st.session_state.form_ext_url = "No"
                st.session_state.form_posts = 0
                st.session_state.form_followers = 0
                st.session_state.form_following = 0
                st.rerun()

        st.markdown("<hr style='margin: 1rem 0; opacity: 0.15;'>", unsafe_allow_html=True)

        with st.form("account_form"):
            col_left, col_right = st.columns([1.2, 1])

            with col_left:
                st.markdown("#### Account Identity & Content")
                username_input = st.text_input("Username", value=st.session_state.form_username, placeholder="e.g. john_doe_99")
                fullname_input = st.text_input("Full Name", value=st.session_state.form_fullname, placeholder="e.g. John Doe")
                bio_input = st.text_area("Bio / Description", value=st.session_state.form_bio, placeholder="Profile biography text...", height=110)

            with col_right:
                st.markdown("#### Metadata & Social Metrics")
                m_c1, m_c2 = st.columns(2)
                with m_c1:
                    pic_idx = 0 if st.session_state.form_profile_pic == "Yes" else 1
                    profile_pic_sel = st.selectbox("Profile Picture Present?", ["Yes", "No"], index=pic_idx)
                    
                    priv_idx = 0 if st.session_state.form_private == "Public" else 1
                    private_sel = st.selectbox("Account Privacy", ["Public", "Private"], index=priv_idx)
                    
                    url_idx = 1 if st.session_state.form_ext_url == "Yes" else 0
                    ext_url_sel = st.selectbox("External URL in Bio?", ["No", "Yes"], index=url_idx)

                with m_c2:
                    posts_val = st.number_input("Total Posts", min_value=0, value=int(st.session_state.form_posts), step=1)
                    followers_val = st.number_input("Followers Count", min_value=0, value=int(st.session_state.form_followers), step=10)
                    following_val = st.number_input("Following Count", min_value=0, value=int(st.session_state.form_following), step=10)

            submit_btn = st.form_submit_button("🔍 Run Account Verification", use_container_width=True)

        if submit_btn:
            profile_pic_int = 1 if profile_pic_sel == "Yes" else 0
            private_int = 1 if private_sel == "Private" else 0
            ext_url_int = 1 if ext_url_sel == "Yes" else 0

            extracted = extract_and_engineer_features(
                username=username_input,
                fullname=fullname_input,
                bio=bio_input,
                profile_pic=profile_pic_int,
                external_url=ext_url_int,
                private=private_int,
                posts=posts_val,
                followers=followers_val,
                following=following_val
            )

            fake_prob, raw_features_df = preprocess_and_predict(
                extracted, ann_model, scaler, feature_order
            )

            st.markdown("<hr style='margin: 1.5rem 0; opacity: 0.2;'>", unsafe_allow_html=True)
            st.markdown("### 📋 Verification Verdict")

            risk_flags = []
            if extracted['nums_len_username'] > 0.30:
                risk_flags.append(f"High username digit ratio: {extracted['nums_len_username']*100:.1f}% digits in username")
            if extracted['name_eq_username'] == 1:
                risk_flags.append("Full name is identical to username (matches bot automation pattern in training data)")
            if extracted['profile_pic'] == 0:
                risk_flags.append("Missing profile picture (default avatar)")
            if extracted['following_over_followers'] > 5.0 and following_val > 100:
                risk_flags.append(f"Highly asymmetric follow ratio ({extracted['following_over_followers']:.1f}x more following than followers)")
            if extracted['posts'] == 0 and following_val > 50:
                risk_flags.append(f"0 published posts despite following {following_val} accounts")
            if extracted['is_empty_bio'] == 1:
                risk_flags.append("Empty biography/profile description")

            res_col1, res_col2 = st.columns([1.1, 1.2])

            with res_col1:
                is_fake = fake_prob >= 0.50
                if is_fake:
                    st.markdown(f"""
                    <div class="verdict-fake">
                        <span style="font-size: 1.3rem; font-weight: 700; color: #b91c1c;">⚠️ Verdict: SUSPICIOUS / FAKE ACCOUNT</span><br>
                        <span style="color: #7f1d1d; font-size: 0.95rem;">
                            High probability of being automated, spam, or misleading.
                        </span>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="verdict-genuine">
                        <span style="font-size: 1.3rem; font-weight: 700; color: #15803d;">✅ Verdict: GENUINE / AUTHENTIC ACCOUNT</span><br>
                        <span style="color: #14532d; font-size: 0.95rem;">
                            Profile indicators align with authentic human behavioral distributions.
                        </span>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown(f"**Model Fake Probability:** `{fake_prob:.4f}` ({fake_prob*100:.1f}%)")
                st.progress(fake_prob)

                st.caption(f"Decision threshold: **0.50** (CV-optimal threshold: **0.45**)")

            with res_col2:
                st.markdown("##### 🚩 Behavioral Risk Analysis")
                if risk_flags:
                    for rf in risk_flags:
                        st.markdown(f"- ⚠️ {rf}")
                else:
                    st.markdown("- ✅ No suspicious behavioral anomaly detected.")
                    st.markdown("- ✅ Organic follower-to-following ratio.")
                    st.markdown("- ✅ Natural naming and bio structure.")

            # Expander: "How the model sees this account"
            with st.expander("🔍 How the model sees this account (All 14 Engineered Features)"):
                display_df = pd.DataFrame([
                    {"Feature Name": k, "Extracted Value": v} for k, v in extracted.items()
                ])
                st.dataframe(display_df, use_container_width=True, hide_index=True)

    with tab_performance:
        st.markdown("### 📊 Model Results")
        st.markdown("""
        All model tuning and hyperparameter selection strictly followed a **5-Fold Stratified Cross-Validation** strategy on `train.csv` (576 samples). 
        To eliminate data leakage, the `StandardScaler` was fit strictly within each fold. Evaluation on `test.csv` (120 samples) was executed only once for final reporting.
        """)

        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        with mc1:
            st.markdown('<div class="metric-card"><h4>Test Accuracy</h4><p>95.0%</p></div>', unsafe_allow_html=True)
        with mc2:
            st.markdown('<div class="metric-card"><h4>Test Precision</h4><p>93.5%</p></div>', unsafe_allow_html=True)
        with mc3:
            st.markdown('<div class="metric-card"><h4>Test Recall</h4><p>96.7%</p></div>', unsafe_allow_html=True)
        with mc4:
            st.markdown('<div class="metric-card"><h4>Test F1-Score</h4><p>95.1%</p></div>', unsafe_allow_html=True)
        with mc5:
            st.markdown('<div class="metric-card"><h4>Test ROC-AUC</h4><p>0.988</p></div>', unsafe_allow_html=True)

        st.markdown("<hr style='margin: 1.5rem 0; opacity: 0.15;'>", unsafe_allow_html=True)

        st.markdown("#### 📊 Evaluation Visualizations")
        
        cm_path = os.path.join(PROJECT_ROOT, 'outputs', 'tabular_confusion_matrix.png')
        cv_path = os.path.join(PROJECT_ROOT, 'outputs', 'model_comparison.png')
        roc_path = os.path.join(PROJECT_ROOT, 'outputs', 'tabular_roc_curve.png')
        curves_path = os.path.join(PROJECT_ROOT, 'outputs', 'tabular_training_curves.png')

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            cm_uri = load_embedded_image(cm_path)
            if cm_uri:
                st.image(cm_uri, caption="Tuned Deep ANN Confusion Matrix on Test Set", use_container_width=True)
            else:
                st.warning("Confusion matrix chart not found at outputs/tabular_confusion_matrix.png")

            cv_uri = load_embedded_image(cv_path)
            if cv_uri:
                st.image(cv_uri, caption="Cross-Validation Comparison Bar Chart", use_container_width=True)
            else:
                st.warning("Cross-validation comparison bar chart not found at outputs/model_comparison.png")

        with p_col2:
            roc_uri = load_embedded_image(roc_path)
            if roc_uri:
                st.image(roc_uri, caption="ROC Curves for Tuned Models on Held-Out Test Set", use_container_width=True)
            else:
                st.warning("ROC curves chart not found at outputs/tabular_roc_curve.png")

            curves_uri = load_embedded_image(curves_path)
            if curves_uri:
                st.image(curves_uri, caption="Tuned ANN Training Loss & Accuracy Curves", use_container_width=True)
            else:
                st.warning("ANN training curves chart not found at outputs/tabular_training_curves.png")

if __name__ == '__main__':
    main()
