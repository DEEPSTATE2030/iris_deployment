import streamlit as st
import numpy as np
import pandas as pd
import joblib

#loading Model
model=joblib.load('model.pkl')

st.title('Iris Species Prediction')
st.write('Please enter the features of the iris flower')

sepal_length=st.number_input('Sepal length(cm)',min_value=0.0,max_value=10.0,step=0.1)
sepal_width=st.slider('Sepal_width(cm)',0,10,4)
petal_length=st.slider('Petal_length(cm)',0,10,2)
petal_width=st.slider('Petal_width(cm)',0,10,6)

if st.button('Predict'):
    input_features=np.array([[sepal_length,sepal_width,petal_length,petal_width]])

    #make prediction
    prediction=model.predict(input_features)

    species={0:'Setosa',1:'Versicolor',2:'Virginica'}
    predicted_species=species[prediction[0]]

    #displaying output 
    st.success(f'The predicted species is: {predicted_species}')