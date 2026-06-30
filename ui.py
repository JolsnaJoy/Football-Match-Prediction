import streamlit as st
import joblib as jb
import numpy as np
 

model            = jb.load("model1.pkl")
scaler           = jb.load("scalar1.pkl")
y_encoder        = jb.load("y_encoder.pkl")
feature_encoders = jb.load("feature_encoders.pkl")

st.set_page_config(
    page_title="Football Match Predictor",
    page_icon="⚽",
    layout="wide"

)

with st.sidebar:

    st.image(
        "https://cdn-icons-png.flaticon.com/512/53/53283.png",
        width=80
    )

    st.title("⚽ Project Information")

    st.markdown("---")

    st.subheader("📌 Required Inputs")

    st.markdown("""
    ✔ Goals Scored (HTGS)

    ✔ Home Team Points (HTP)

    ✔ Away Team Points (ATP)

    ✔ Home Goal Difference (HTGD)

    ✔ Away Goal Difference (ATGD)

    ✔ Home Team Form (HTFormPtsStr)

    ✔ Away Team Form (ATFormPtsStr)

    ✔ Last Home Match Result (HM1)

    ✔ Difference in Points (DiffPts)

    ✔ Difference in Form Points (DiffFormPts)
    """)

    st.markdown("---")

    st.subheader("🤖 Machine Learning Model")

    st.info("""
    **Algorithm:** Random Forest Classifier

    **Trees:** 1500

    **Maximum Depth:** 8

    **Minimum Split:** 5

    **Minimum Leaf:** 2
    """)

    st.markdown("---")

    st.subheader("📈 Model Performance")

    st.metric("Accuracy", "79.09%")  

    st.metric("Features Used", "10")

    st.metric("Target Classes", "2")

    st.markdown("---")

    st.subheader("🎯 Prediction Classes")

    st.success("🏆 H → Home Team Win")

    st.warning("⚔️ NH → Not Home Win")

    st.markdown("---")

    st.subheader("🛠 Technologies Used")

    st.write("""
    • Python

    • Pandas

    • NumPy

    • Scikit-Learn

    • Streamlit

    • Joblib
    """)

  

st.markdown("""
<style>
header{
    background:transparent;
}

footer{
    visibility:hidden;
}

.block-container{
    padding-top:1rem;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a,
        #111827,
        #1e293b
    );
}

.main-title{
    text-align:center;
    font-size:55px;
    font-weight:bold;
    color:white;
}

.sub-title{
    text-align:center;
    color:#cbd5e1;
    font-size:20px;
    margin-bottom:20px;
}

.block-container{
    padding-top:1rem;
}

.card{
    background:#111827;
    padding:20px;
    border-radius:15px;
    border:1px solid #374151;
    box-shadow:0px 0px 15px rgba(59,130,246,0.3);
}

.diff-card-green{
    background:linear-gradient(135deg,#064e3b,#065f46);
    padding:20px;
    border-radius:15px;
    text-align:center;
    color:white;
}

.diff-card-blue{
    background:linear-gradient(135deg,#1e3a8a,#2563eb);
    padding:20px;
    border-radius:15px;
    text-align:center;
    color:white;
}

.diff-card-purple{
    background:linear-gradient(135deg,#581c87,#9333ea);
    padding:20px;
    border-radius:15px;
    text-align:center;
    color:white;
}

.diff-card-orange{
    background:linear-gradient(135deg,#92400e,#f59e0b);
    padding:20px;
    border-radius:15px;
    text-align:center;
    color:white;
}

.result-box{
    background:linear-gradient(
    135deg,
    #064e3b,
    #14532d
    );
    border-radius:20px;
    padding:30px;
    text-align:center;
    color:white;
    border:2px solid #22c55e;
}

</style>
""", unsafe_allow_html=True)
st.markdown("""
<div style="margin-top:40px;"></div>
<div class='main-title'>
⚽ FOOTBALL MATCH PREDICTOR
</div>
""", unsafe_allow_html=True)


st.markdown("Fill in the match stats below and click **Predict** to see the outcome.")


st.divider()
col1, col2 = st.columns(2)
 
with col1:
    st.subheader("🏡 Home Team")
    HTGS  = st.number_input("Goals Scored (HTGS)", min_value=0, step=1)
    HTP   = st.number_input("Points (HTP)", min_value=0, step=1)
    HTGD  = st.number_input("Goal Difference (HTGD)", step=1)
    HTFormPtsStr = st.selectbox(
        "Last 5 Form (HTFormPtsStr)",
        options=sorted(feature_encoders['HTFormPtsStr'].classes_.tolist())
    )
    HM1 = st.selectbox(
        "Last Match Result (HM1)",
        options=sorted(feature_encoders['HM1'].classes_.tolist())
    )
 

with col2:
    st.subheader("✈️ Away Team")

    ATP = st.number_input("Points (ATP)", min_value=0, step=1)

    ATGD = st.number_input("Goal Difference (ATGD)", step=1)

    ATFormPtsStr = st.selectbox(
        "Last 5 Form (ATFormPtsStr)",
        options=sorted(feature_encoders['ATFormPtsStr'].classes_.tolist())
    )


DiffPts = HTP - ATP

def form_points(form):
    points = 0

    for ch in form:
        if ch == "W":
            points += 3
        elif ch == "D":
            points += 1
    return points

DiffFormPts = form_points(HTFormPtsStr) - form_points(ATFormPtsStr)
st.subheader("📊 Difference Statistics")

c1, c2 = st.columns(2)

with c1:
    st.metric(
        "🏆 Difference in Points",
        DiffPts
    )

with c2:
    st.metric(
        "📈 Difference in Form Points",
        DiffFormPts
    )




st.divider()
if st.button("🔮 Predict Match Outcome", use_container_width=True):
    
        
        HTFormPtsStr_enc = feature_encoders['HTFormPtsStr'].transform([HTFormPtsStr])[0]
        ATFormPtsStr_enc = feature_encoders['ATFormPtsStr'].transform([ATFormPtsStr])[0]
        HM1_enc          = feature_encoders['HM1'].transform([HM1])[0]
 
        user_input = np.array([[
            HTGS, HTP, ATP, HTGD, ATGD,
            HTFormPtsStr_enc, ATFormPtsStr_enc,
            HM1_enc,
            DiffPts, DiffFormPts
        ]])

        
        scaled_input = scaler.transform(user_input)

        prediction = model.predict(scaled_input)

        result_label = y_encoder.inverse_transform(prediction)[0]

        proba = model.predict_proba(scaled_input)[0]

        st.write("Prediction:", result_label)

        if result_label == "H":

            st.balloons()

            st.markdown("""
            <div class='result-box'>
            <h1>🏆 HOME TEAM WIN 🏆</h1>
            <h2>🎉🎊🥳⚽🔥</h2>
            <h3>Congratulations Home Team!</h3>
            </div>
            """, unsafe_allow_html=True)

        elif result_label == "NH":

            st.markdown("""
            <div class='result-box'>
            <h1>⚔️ NOT HOME WIN ⚔️</h1>
            </div>
            """, unsafe_allow_html=True)

        st.subheader("Prediction Confidence")

        for cls, prob in zip(y_encoder.classes_, proba):
            st.progress(float(prob))
            st.write(f"{cls} : {prob*100:.2f}%")