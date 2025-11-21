import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

def load_css():
    try:
        with open('style.css') as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning("style.css file not found. Running with default styling.")


clf = joblib.load("churn_prediction.pkl")
sc = clf.scalar

st.set_page_config(layout="wide")

def pre_process_data(cust_data):
    # Drop customerID if exists
    cust_data = cust_data.drop(columns=['customerID', 'churn'], errors='ignore')


    # Convert TotalCharges to numeric
    cust_data['TotalCharges'] = pd.to_numeric(cust_data['TotalCharges'], errors='coerce')

    # Fill missing TotalCharges
    cust_data['TotalCharges'] = cust_data['TotalCharges'].fillna(cust_data['TotalCharges'].median())

    # Create premium column
   # cust_data['premium'] = cust_data['Contract'].map({
    #    'Month-to-month': 'No',
     #   'One year': 'Yes',
      #  'Two year': 'Yes'
    #})

    # Label encode
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    for col in cust_data.select_dtypes(include='object').columns:
        cust_data[col] = le.fit_transform(cust_data[col])

    # Apply your scaler (use correct variable name)
    cust_data = sc.transform(cust_data)

    return cust_data

def main():
    load_css()
    st.title("Chustomer Churn Prediction")

    #file upload
    st.header("Upload the customer Data")
    file = st.file_uploader("Upload CUstomer Data",type=['csv'])

    if file is not None:
        print("file",file)
        #read csv file
        test_data = pd.read_csv(file)
        final_data = pre_process_data(test_data)
        prediction = clf.predict(final_data)

        test_data["churn"] = prediction
        #Download button
        st.write('### Download Predicted Churn Report')
        st.download_button(
            label="Download CSV File",
            data=test_data.to_csv(index=False),
            file_name="processed_data.csv",
            mime="text/csv"
)

        pie_chart_col, csv_col = st.columns(2)
        with pie_chart_col:
            st.write("###churn report")
            test_data["churn"] = test_data["churn"].replace({0.0:"Not a churn",1.0:"Churn"})
            churn_counts=test_data["churn"].value_counts()
            fig = px.pie(values=churn_counts.values,names=churn_counts.index,title="Churn Distribution")
            st.plotly_chart(fig)

        with csv_col:
            st.dataframe(test_data)

if __name__ == "__main__":
    main()