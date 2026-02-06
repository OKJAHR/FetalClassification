import streamlit as st 
import pandas as pd
import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier


df = pd. read_csv("../FetalHealtClassification_BeyzanurOkyar/Datasets/Fetal_Health_Cleaned.csv")

st.title("Fetal Sınıflandırma Uygulaması")

#prolongued_decelerations = st.slider('Prolongued Decelerations Değeri (Bebeğin kalp atışlarında uzun süreli bir hız azalması veya düşüşü)',
#                                   min_value =float(df["prolongued_decelerations"].min()),
#                                   max_value =float(df["prolongued_decelerations"].max()),
#                                  value =float(df["prolongued_decelerations"].mean()))

prolongued_decelerations = st.radio("Prolongued Decelerations Değeri (Bebeğin kalp atışlarında uzun süreli bir hız azalması veya düşüşü)",
                                    ["0.0","0.002","0.001","0.003","0.004","0.005"])






abnormal_short_term_variability = st.slider('Abnormal Short Term Variability',
                                   min_value=float(df["abnormal_short_term_variability"].min()),
                                   max_value=float(df["abnormal_short_term_variability"].max()),
                                   value=float(df["abnormal_short_term_variability"].mean()))

percentage_of_time_with_abnormal_long_term_variability = st.slider('Percentage Of_time_with_abnormal_long_term_variability',
                                   min_value=float(df["percentage_of_time_with_abnormal_long_term_variability"].min()),
                                   max_value=float(df["percentage_of_time_with_abnormal_long_term_variability"].max()),
                                   value=float(df["percentage_of_time_with_abnormal_long_term_variability"].mean()))

histogram_mode = st.slider('Histogram Mode',
                                   min_value=float(df["histogram_mode"].min()),
                                   max_value=float(df["histogram_mode"].max()),
                                   value=float(df["histogram_mode"].mean()))

histogram_mean = st.slider('Histogram Mean',
                                   min_value=float(df["histogram_mean"].min()),
                                   max_value=float(df["histogram_mean"].max()),
                                   value=float(df["histogram_mean"].mean()))

histogram_median = st.slider('Histogram Median',
                                   min_value=float(df["histogram_median"].min()),
                                   max_value=float(df["histogram_median"].max()),
                                   value=float(df["histogram_median"].mean()))


df = pd.DataFrame({
    'prolongued_decelerations': [prolongued_decelerations],
    'abnormal_short_term_variability': [abnormal_short_term_variability],
    'percentage_of_time_with_abnormal_long_term_variability': [percentage_of_time_with_abnormal_long_term_variability],
    'histogram_mode': [histogram_mode],
    'histogram_mean': [histogram_mean],
    'histogram_median': [histogram_median]
})

with open('../FetalHealtClassification_BeyzanurOkyar/Models/Fetal_Saglıgı_Model.pkl','rb') as f:
    model = pickle.load(f)

fetal_health = {1:"Normal",2:"Şüpheli",3:"Hasta"}

if st.button('Predict', key='predict'):
    pred = model.predict(df)[0]
    st.write(f"Fetal Sağlığı: {fetal_health[pred]}")