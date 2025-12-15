import streamlit as st
import pandas as pd
import pickle

# ===============================
# LOAD MODEL CLUSTER
# ===============================
kmeans_model = pickle.load(open('cluster.pkl', 'rb'))

# ===============================
# FUNGSI PREPROCESSING
# ===============================
def Preprocess(new_data):

    # Final score
    new_data['final score'] = new_data[
        ['math score', 'reading score', 'writing score']
    ].mean(axis=1)

    # Normalisasi
    new_data['math score'] = (new_data['math score'] - 66.6255060728745) / 14.409394002128439
    new_data['reading score'] = (new_data['reading score'] - 69.64068825910931) / 14.016759556402102
    new_data['writing score'] = (new_data['writing score'] - 68.56680161943319) / 14.525266777849469

    # Encoding
    gender_map = {'female': 0, 'male': 1}
    race_map = {
        'group A': 0, 'group B': 1, 'group C': 2,
        'group D': 3, 'group E': 4
    }
    parent_education = {
        "associate's degree": 0,
        "bachelor's degree": 1,
        'high school': 2,
        "master's degree": 3,
        'some college': 4,
        'some high school': 5
    }
    lunch_map = {'free/reduced': 0, 'standard': 1}
    course_map = {'completed': 0, 'none': 1}

    kolom_kategorikal = [
        'gender',
        'race/ethnicity',
        'parental level of education',
        'lunch',
        'test preparation course'
    ]

    mapping_ = [
        gender_map,
        race_map,
        parent_education,
        lunch_map,
        course_map
    ]

    for kolom, my_map in zip(kolom_kategorikal, mapping_):
        new_data[kolom] = new_data[kolom].map(my_map)

    return new_data

# ===============================
# KONFIGURASI HALAMAN
# ===============================
st.set_page_config(
    page_title="Prediksi Klaster Siswa",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Prediksi Klaster Siswa")
st.write("Menentukan klaster performa siswa menggunakan K-Means")

st.divider()

# ===============================
# INPUT DATA
# ===============================
st.subheader("📌 Input Data Siswa")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["male", "female"])
    race = st.selectbox(
        "Race / Ethnicity",
        ["group A", "group B", "group C", "group D", "group E"]
    )
    parental_edu = st.selectbox(
        "Parental Level of Education",
        [
            "associate's degree",
            "bachelor's degree",
            "high school",
            "master's degree",
            "some college",
            "some high school"
        ]
    )

with col2:
    lunch = st.selectbox("Lunch", ["standard", "free/reduced"])
    test_prep = st.selectbox("Test Preparation Course", ["completed", "none"])
    math_score = st.slider("Math Score", 0, 100, 70)
    reading_score = st.slider("Reading Score", 0, 100, 70)
    writing_score = st.slider("Writing Score", 0, 100, 70)

# ===============================
# PREDIKSI
# ===============================
if st.button("🔍 Prediksi Klaster"):
    new_df = pd.DataFrame({
        'gender': [gender],
        'race/ethnicity': [race],
        'parental level of education': [parental_edu],
        'lunch': [lunch],
        'test preparation course': [test_prep],
        'math score': [math_score],
        'reading score': [reading_score],
        'writing score': [writing_score]
    })

    st.write("📄 Data Awal")
    st.dataframe(new_df)

    processed_df = Preprocess(new_df)

    st.write("⚙️ Data Setelah Preprocessing")
    st.dataframe(processed_df)

    cluster = kmeans_model.predict(processed_df)[0]

    # Interpretasi klaster
    if cluster == 0:
        st.success("✅ **Cluster 0 – Performa Baik**")
    elif cluster == 1:
        st.warning("⚠️ **Cluster 1 – Performa Kurang**")
    elif cluster == 2:
        st.info("ℹ️ **Cluster 2 – Performa Cukup**")
    else:
        st.write(f"Cluster {cluster}")
