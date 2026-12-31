from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Stress Check", page_icon="🌿")
BASE = Path(__file__).parent


@st.cache_resource
def load_files():
    return (joblib.load(BASE / "student_stress_model_1.pkl"),
            joblib.load(BASE / "scaler.pkl"))


model, scaler = load_files()

st.title("Student Stress Check")
st.write("Apni daily routine bharo aur dekho model kya andaza lagata hai.")

# Same encoding as the notebook
TYPES = {"School": 0, "College": 1, "Working student": 2}
student = st.radio("Aap kaun ho?", list(TYPES), index=1, horizontal=True)

st.subheader("Aapka din")
sleep = st.slider("Sleep (hours)", 2.0, 10.0, 6.5, 0.5)
study = st.slider("Study (hours)", 0.0, 16.0, 4.5, 0.5)
social = st.slider("Social media (hours)", 0.0, 10.0, 3.5, 0.5)

# 24-hour bar: shows where the day goes
free = 24 - sleep - study - social
parts = [("Sleep", sleep, "#5661b3"), ("Study", study, "#2a9d8f"),
         ("Social media", social, "#e76f9a"),
         ("Baaki", max(free, 0), "#9995")]
bar = "".join(f'<div style="width:{h / 24 * 100}%;background:{c}"></div>'
              for _, h, c in parts)
key = " &nbsp; ".join(f'<span style="color:{c}">■</span> {n} {h:g}h'
                      for n, h, c in parts)
st.markdown(
    f'<div style="display:flex;height:32px;border-radius:8px;overflow:hidden">'
    f'{bar}</div><small>{key}</small>',
    unsafe_allow_html=True,
)

st.subheader("Padhai aur support")
attendance = st.slider("Attendance (%)", 0, 100, 80)
pressure = st.slider("Exam pressure (1 = kam, 10 = bahut)", 1, 10, 5)
support = st.slider("Family support (1 = kam, 10 = bahut)", 1, 10, 6)

if free < 0:
    st.error("Total 24 hours se zyada ho gaya. Sleep, study ya social media kam karo.")

if st.button("Stress check karo", type="primary",
             use_container_width=True, disabled=free < 0):
    row = pd.DataFrame(
        [[TYPES[student], sleep, study, social, attendance, pressure, support]],
        columns=scaler.feature_names_in_,
    )
    scaled = pd.DataFrame(scaler.transform(row), columns=row.columns)
    prob = float(model.predict_proba(scaled)[0][1])

    if model.predict(scaled)[0] == 1:
        st.warning("**Stress hone ke chances zyada hain.** Kisi bharose wale "
                   "insaan ya counsellor se baat karna madad kar sakta hai.")
    else:
        st.success("**Stress ke chances kam hain.**")

    st.progress(prob, text=f"Stress probability: {prob:.0%}")
    st.caption("Yeh ML model ka andaza hai, medical diagnosis nahi.")
