import streamlit as st
from sklearn import linear_model
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from streamlit_option_menu import option_menu
import plotly.express as px

st.set_page_config(layout="wide")

select = option_menu(
    menu_title=None,
    options=["Home", "Predict Price", "About Tesla Y"],
    orientation="horizontal"
)

df = pd.read_csv("teslay.csv")

if select == "Home":
    st.title("Tesla Y Model Price Analysis for 2024 and 2025")

    col5, col6, col7, col8 = st.columns(4)
    with col5:
        st.metric("Total colors of cars", df["color"].nunique())
    with col6:
        st.metric("Average Prices of Tesla Y Model", round(df["price"].mean(), 2))
    with col7:
        st.metric("Maximum Price of Tesla Y Model", round(df["price"].max(), 2))
    with col8:
        st.metric("Minimum Price of Tesla Y Model", round(df["price"].min(), 2))

    col3, col4 = st.columns(2)
    with col3:
        st.title("Total Value Count Color wise!")
        df2 = df["color"].value_counts()
        st.dataframe(df2)

    with col4:
        st.title("Year wise (model) price trend!")
        date_year = df.groupby("year")["price"].mean().reset_index()
        fig = px.line(date_year, x="year", y="price", title="Price Trend")
        st.plotly_chart(fig)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Raw Data set")
        st.dataframe(df)

    with col2:
        st.subheader("Color Wise Dataset")
        fig_price = px.bar(df, x="color", y="price", text="color", color="color")
        st.plotly_chart(fig_price)

if select == "Predict Price":
    st.title("Predict the price of Tesla Y Model")

    le = LabelEncoder()
    df['color'] = le.fit_transform(df['color'])

    x = df[["year", "km", "color"]]
    y = df.price

    model = linear_model.LinearRegression()
    model.fit(x, y)

    col9, col10 = st.columns(2)
    with col9:
        st.info("by Selecting year, color, and km's")
        year = st.selectbox("Enter year:", [2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027, 2028])
        km = int(st.number_input("Enter Kilometers:", min_value=6000))
        color = st.selectbox("select color", le.classes_)
        pred = st.button("Predict")

    with col10:
        col_ch = le.transform([color])[0]
        predicted_price = model.predict([[year, km, col_ch]])
        score = model.score(x, y)
        acuracy = int(score * 100)
        st.metric("Accuracy of Current Model as per recent data!", acuracy, "%")

        if pred:
            if color:
                col_ch = le.transform([color])[0]
                predicted_price = model.predict([[year, km, col_ch]])
                st.balloons()
                score = model.score(x, y)
                acuracy = int(score * 100)
                st.subheader("How accurate the predicted price is!")
                st.info(f"{acuracy}%")
                st.subheader("Here is your Predicted Price for Tesla Y")
                predic = int(predicted_price[0])
                st.info(predic)

            existing_data = pd.read_csv("teslay.csv")
            new_data = pd.DataFrame({"year": [year], "km": [km], "color": [color], "price": [predic]})
            updated_data = pd.concat([existing_data, new_data])
            updated_data.to_csv("teslay.csv", index=False)

if select == "About Tesla Y":
    st.title(" About Tesla Model Y")
    st.image("model.png", width=1000)

    st.markdown("---")

    st.subheader(" Overview")
    st.write("""
    Tesla Model Y is a fully electric compact SUV manufactured by Tesla, Inc. 
    It was first delivered in March 2020 and has quickly become one of the 
    best-selling electric vehicles in the world.
    """)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("⚡ Key Features")
        st.markdown("""
        - ✅ **All Electric** — Zero fuel, zero emissions
        - ✅ **Autopilot** — Advanced driver assistance system
        - ✅ **Over-the-Air Updates** — Software updates automatically
        - ✅ **Panoramic Glass Roof** — Full glass roof experience
        - ✅ **7 Seater Option** — Optional third row seating
        - ✅ **Large Touchscreen** — 15.4 inch center display
        - ✅ **All-Wheel Drive** — Available in dual motor AWD
        """)

    with col2:
        st.subheader(" Specifications")
        specs_data = {
            "Feature": ["Range", "Top Speed", "0-60 mph", "Seating", "Cargo Space", "Charging", "Warranty"],
            "Details": ["330+ miles", "135-155 mph", "3.5 seconds", "5-7 passengers", "68 cubic feet", "Supercharger V3", "4 years / 50,000 miles"]
        }
        specs_df = pd.DataFrame(specs_data)
        st.dataframe(specs_df, hide_index=True, use_container_width=True)

        st.markdown("---")

        col3, col4, col5 = st.columns(3)

    with col3:
        st.info("🔋 Battery\n\n Long Range battery pack with up to 330 miles on a single charge")

    with col4:
        st.info("🛡️ Safety\n\n 5-Star safety rating in every category by NHTSA")

    with col5:
        st.info("📱 Technology\n\n Full Self Driving capability with regular OTA software updates")

    st.markdown("---")

    st.subheader("Available Colors")
    colors_data = {
        "Color": ["Pearl White", "Solid Black", "Midnight Silver", "Deep Blue", "Red Multi-Coat"],
        "Type": ["Multi-Coat", "Solid", "Metallic", "Metallic", "Multi-Coat"],
        "Extra Cost": ["Free", "$1,500", "$1,500", "$1,500", "$2,000"]
    }
    colors_df = pd.DataFrame(colors_data)
    st.dataframe(colors_df, hide_index=True, use_container_width=True)

    st.markdown("---")
    st.caption("Data source: Tesla Official Website | For more info visit tesla.com")

if st.button("👩‍💻 About the Developer"):
        st.markdown("---")
        st.title("👩‍💻 Fatima Rehman")
        st.subheader("Web & Data Developer")
        st.write("Passionate developer skilled in building intelligent web applications using Python and Machine Learning.")

        st.markdown("---")

        col3, col4, col5 = st.columns(3)
        with col3:
            st.info("🐍 Python\n\nExpert in Python programming and data manipulation")
        with col4:
            st.info("🤖 Machine Learning\n\nBuilt ML models using Scikit-learn and real datasets")
        with col5:
            st.info("🌐 Streamlit\n\nDeveloped interactive web apps using Streamlit framework")

        st.markdown("---")

        st.subheader("📁 About This Project")
        st.success("""
        ✅ This project — **Tesla Model Y Price Predictor** — was designed and developed by Fatima Rehman.
        
        **What's included:**
        - 📊 Data Analysis Dashboard
        - 🤖 ML-based Price Prediction Model
        - 🚗 Tesla Model Y Information Page
        - 🎨 Interactive Charts using Plotly
        - 💾 Dynamic CSV Data Updating
        """)

        st.markdown("---")
        st.caption("© 2024 Fatima Rehman | Built with ❤️ using Python & Streamlit")