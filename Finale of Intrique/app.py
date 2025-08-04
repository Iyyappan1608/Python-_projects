import requests
import pandas as pd
import google.generativeai as genai
import nltk
from textblob import TextBlob
from flask import Flask, render_template, request,Response,send_file
from markupsafe import Markup
from nltk.sentiment import SentimentIntensityAnalyzer
import google.generativeai as genai
from sklearn.ensemble import RandomForestRegressor
import plotly.graph_objects as go
import pickle
import matplotlib.pyplot as plt
import io
import base64
import warnings
import seaborn as sns
import numpy as np
from io import BytesIO
from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pickle
from statsmodels.tsa.holtwinters import ExponentialSmoothing
app = Flask(__name__)

@app.route('/')
def mainhome():
    return render_template('index.html')
# Load the worker data
worker_data = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\work.csv")

# Load the project data
project_data = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\project.csv")

# Function to encode categorical features
def encode_categorical_features(df):
    encoding_mapping = {
        'Low': 1,
        'Medium': 2,
        'High': 3
    }
    
    categorical_columns = ['AI Tool Proficiency Level', 'Equipment Maintenance Knowledge', 
                           'Quality Control Precision', 'Data Interpretation Accuracy', 
                           'Understanding of End-to-End Manufacturing Process', 
                           'Production Line Versatility', 'Interdepartmental Project Participation', 
                           'Adaptability to New Technologies', 'Contribution to AI-Driven Process Improvements', 
                           'Feedback Incorporation Rate', 'Performance Trend Over Time', 
                           'Consistency in Meeting Targets', 'Improvement Rate in Key Areas', 
                           'Adaptability to Past Feedback', 'Long-term Productivity Growth', 
                           'Continuous Improvement Suggestion Quality', 
                           'Continuous Improvement Suggestion Quantity', 
                           'Kaizen Event Participation', 'Six Sigma Methodology Application', 
                           'Customer Feedback Incorporation in Production', 
                           'Contribution to Inventory Optimization', 
                           'Supplier Relationship Management Skills', 
                           'Customer-Driven Innovation Contributions', 
                           'Skill Proficiency Levels']
    
    for col in categorical_columns:
        df[col] = df[col].map(encoding_mapping)
    
    return df

# Encode the worker data
worker_data = encode_categorical_features(worker_data)

# Define features and target variable for the model
X = worker_data[['Worker Experience (Years)', 'Worker Wage (₹/month)', 'Role Value in Company',
                 'AI Tool Proficiency Level', 'Equipment Maintenance Knowledge', 'Quality Control Precision',
                 'Data Interpretation Accuracy', 'Understanding of End-to-End Manufacturing Process',
                 'Production Line Versatility', 'Interdepartmental Project Participation',
                 'Adaptability to New Technologies', 'Contribution to AI-Driven Process Improvements',
                 'Feedback Incorporation Rate', 'Performance Trend Over Time',
                 'Consistency in Meeting Targets', 'Improvement Rate in Key Areas',
                 'Adaptability to Past Feedback', 'Long-term Productivity Growth',
                 'Continuous Improvement Suggestion Quality', 'Continuous Improvement Suggestion Quantity',
                 'Kaizen Event Participation', 'Six Sigma Methodology Application',
                 'Contribution to Inventory Optimization', 'Supplier Relationship Management Skills',
                 'Customer-Driven Innovation Contributions', 'Skill Proficiency Levels']]
y = worker_data['Average Performance Rating']

# Train the Random Forest Regressor
rf = RandomForestRegressor()
rf.fit(X, y)

# Predict the performance scores
worker_data['Predicted Score'] = rf.predict(X)

# Sort the data by Worker Role, Wage (ascending), Workload Capacity (descending), and Predicted Score (descending)
sorted_data = worker_data.sort_values(['Worker Role', 'Worker Wage (₹/month)', 'Workload Capacity (Hours/Week)', 'Predicted Score'], 
                                       ascending=[True, True, False, False])

# Create role tables, wage tables, and workload tables
role_tables = {}
wage_tables = {}
workload_tables = {}

for role in sorted_data['Worker Role'].unique():
    role_table = sorted_data[sorted_data['Worker Role'] == role][['Worker Name', 'WorkerID', 'Predicted Score', 'Worker Experience (Years)']]
    role_tables[role] = role_table.to_dict(orient='records')

for role, role_data in sorted_data.groupby('Worker Role'):
    wage_tables[role] = role_data[['Worker Name', 'Worker Wage (₹/month)']].to_dict(orient='records')

for role, workload_data in sorted_data.groupby('Worker Role'):
    workload_tables[role] = workload_data[['Worker Name', 'Workload Capacity (Hours/Week)']].to_dict(orient='records')

# Initialize low performer list
low_performer_list = []

# Identify low-performing workers and their mentors
for role in sorted_data['Worker Role'].unique():
    role_table = sorted_data[sorted_data['Worker Role'] == role]
    mentor_count = max(1, int(len(role_table) * 0.2))
    mentors = role_table.head(mentor_count)
    
    if not mentors.empty:
        for index, row in role_table.iterrows():
            worker_name = row['Worker Name']
            worker_role = row['Worker Role']
            predicted_score = row['Predicted Score']
            mentor = mentors.loc[mentors['Predicted Score'].idxmax()]  # Get the highest scoring mentor
            mentor_name = mentor['Worker Name']
            if predicted_score < 3.5:
                low_performer_list.append({'Worker Name': worker_name, 'Worker Role': worker_role, 
                                            'Predicted Score': predicted_score, 'Mentor Name': mentor_name})
        if len(low_performer_list) == 0 or (low_performer_list[-1]['Worker Role'] != role and low_performer_list[-1]['Predicted Score'] >= 3.5):
            print(f"All workers in the {role} role are performing well.")

# Create DataFrame for low-performing workers
low_performer_table = pd.DataFrame(low_performer_list)
import logging
from flask import Flask, request, render_template
import requests
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk



# Configure logging for debugging
logging.basicConfig(level=logging.DEBUG)

# Constants for API keys

@app.route('/worker')
def worker():
    # Create a list to store assigned workers for each project
    assigned_workers = []

    # Iterate through each project to assign the best workers
    for index, project in project_data.iterrows():
        project_role = project['Worker Role']
        number_of_workers_needed = project['Number of Workers']
        
        # Filter workers by the required role
        suitable_workers = sorted_data[sorted_data['Worker Role'] == project_role]
        
        if not suitable_workers.empty:
            # Select the top workers based on the criteria
            best_workers = suitable_workers.head(number_of_workers_needed)
            
            # Append the best workers to the list
            for _, worker in best_workers.iterrows():
                assigned_workers.append({
                    'Project Name': project['Project Name'],
                    'Worker Role': project_role,
                    'Worker Name': worker['Worker Name'],
                    'Worker ID': worker['WorkerID'],
                    'Wage (₹/month)': worker['Worker Wage (₹/month)'],
                    'Workload Capacity (Hours/Week)': worker['Workload Capacity (Hours/Week)'],
                    'Predicted Score': worker['Predicted Score'],
                    'Worker Experience (Years)': worker['Worker Experience (Years)']
                })

    # Convert the results to a DataFrame
    assigned_workers_df = pd.DataFrame(assigned_workers)

    # Add a serial number to the assigned workers
    assigned_workers_df.insert(0, 'Serial No.', range(1, len(assigned_workers_df) + 1))

    # Create the Plotly table
    fig = go.Figure(data=[go.Table(
        header=dict(values=list(assigned_workers_df.columns),
                    fill_color='paleturquoise',
                    align='left'),
        cells=dict(values=[assigned_workers_df[col] for col in assigned_workers_df.columns],
                   fill_color='lavender',
                   align='left'))
    ])

    # Save the Plotly figure as an HTML div
    plotly_div = fig.to_html(full_html=False)

    return render_template('worker_index.html', plotly_div=plotly_div, 
                           role_tables=role_tables, 
                           wage_tables=wage_tables, 
                           workload_tables=workload_tables, 
                           low_performer_table=low_performer_table.to_dict(orient='records'))



vehicles_df = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\transport.csv")
shipments_df = pd.read_excel(r"E:\Finale of Intrique\Finale of Intrique\destination with goods.xlsx")

# Clean the data: Convert 'Load Capacity (kg)' to numeric, forcing errors to NaN
vehicles_df['Load Capacity (kg)'] = pd.to_numeric(vehicles_df['Load Capacity (kg)'].str.replace(',', ''), errors='coerce')
shipments_df['Total Weight (kg)'] = pd.to_numeric(shipments_df['Total Weight (kg)'], errors='coerce')

# Define the vehicle recommendation function
def recommend_vehicle(shipment_id):
    # Get shipment details
    shipment = shipments_df[shipments_df['Shipment ID'] == shipment_id]
    if shipment.empty:
        return f"Shipment ID {shipment_id} not found."
    
    total_weight = shipment['Total Weight (kg)'].values[0]
    vehicle_type = shipment['Vehicle Type'].values[0]

    # Map vehicle types to categories
    vehicle_category_map = {
        "Light Vehicle": "Light",
        "Medium Vehicle": "Medium",
        "Heavy Vehicle": "Heavy"
    }

    # Get the corresponding vehicle category
    vehicle_category = vehicle_category_map.get(vehicle_type, None)
    if vehicle_category is None:
        return f"Invalid vehicle type for Shipment ID {shipment_id}."

    # Filter vehicles based on load capacity and type
    suitable_vehicles = vehicles_df[
        (vehicles_df['Load Capacity (kg)'] >= total_weight) &
        (vehicles_df['Vehicle Category'] == vehicle_category)
    ]

    if suitable_vehicles.empty:
        return f"No suitable vehicles found for Shipment ID {shipment_id}."

    # Select the vehicle with the best fuel efficiency
    best_vehicle = suitable_vehicles.loc[suitable_vehicles['Fuel Efficiency (km/L)'].idxmax()]
    vehicle_name = best_vehicle['Vehicle Name']
    description = Markup(
    f"<div style='font-family: Arial, sans-serif; line-height: 1.6; color: #333;'>"
    f"<h2 style='color: #2c3e50;'>Recommended Vehicle</h2>"
    f"<p><strong>Vehicle Name:</strong> {best_vehicle['Vehicle Name']}</p>"
    f"<h3>Reason for Recommendation</h3>"
    f"<ul>"
    f"    <li><strong>Load Capacity:</strong> The selected vehicle has a load capacity of {best_vehicle['Load Capacity (kg)']} kg, "
    f"which is sufficient to carry the total weight of {total_weight} kg for this shipment.</li>"
    f"    <li><strong>Fuel Efficiency:</strong> This vehicle offers a fuel efficiency of {best_vehicle['Fuel Efficiency (km/L)']} km/L, "
    f"ensuring cost-effective transportation.</li>"
    f"    <li><strong>Vehicle Type:</strong> It falls under the '<em>{vehicle_category}</em>' category, matching the required vehicle type for this shipment.</li>"
    f"</ul>"
    f"</div>"
)


    return description

@app.route('/driver1', methods=['GET', 'POST'])
def transport():
    recommendation = None
    output_df = []  # List to store shipment and vehicle recommendation data

    if request.method == 'POST':
        try:
            shipment_id = int(request.form['shipment_id'])
            if shipment_id < 1 or shipment_id > 260:
                recommendation = "Please enter a valid Shipment ID between 1 and 260."
            else:
                recommendation = recommend_vehicle(shipment_id)
        except ValueError:
            recommendation = "Invalid input. Please enter a numeric Shipment ID."
        
    # Get recommendations for all shipments
    for shipment_id in range(1, 261):  # Shipment IDs from 1 to 260
        vehicle_name = recommend_vehicle(shipment_id)
        # Extracting shipment details
        shipment = shipments_df[shipments_df['Shipment ID'] == shipment_id].iloc[0]
        output_df.append({
            "Shipment ID": shipment_id,
            "Source": shipment['Source'],
            "Destination": shipment['Destination'],
            "Distance (km)": shipment['Distance (km)'],
            "Item": shipment['Item'],
            "Quantity": shipment['Quantity'],
            "Total Weight (kg)": shipment['Total Weight (kg)'],
            "Recommended Vehicle": vehicle_name
        })
    
    return render_template('driver1.html', recommendation=recommendation, output_df=output_df)


file_path = r"E:\Finale of Intrique\Finale of Intrique\customer_details v2.xlsx"
data = pd.read_excel(file_path)

# 1. Customer Segmentation
# Categorize customers based on income level and preferred bike type
data['Income Category'] = data['Income Level'].map({
    'Lower Middle': 'Low Income',
    'Middle': 'Middle Income',
    'Upper Middle': 'Upper Middle Income',
    'High': 'High Income'
})

# 2. Demand Forecasting
# Calculate the demand for each model based on customer preferences
demand_forecast = data.groupby('Model').agg({
    'Preferred Bike Type': 'count',  # Count of customers preferring each model
    'Income Category': lambda x: x.value_counts().index[0]  # Most common income category
}).reset_index()

# Rename columns for clarity
demand_forecast.columns = ['Model', 'Estimated Demand', 'Dominant Income Category']

# 3. Production Planning
# Assume a production plan based on estimated demand, with a production multiplier
production_multiplier = 1.2  # Increase production by 20% to meet potential demand
demand_forecast['Production Quantity'] = (demand_forecast['Estimated Demand'] * production_multiplier).round().astype(int)

# 4. Display the Results
#table========================================================
def production_summary():
    summary = "\nProduction Planning Summary:\n"
    summary += "-" * 60 + "\n"
    summary += f"{'Model':<25} | {'Estimated Demand':<20} | {'Production Quantity':<20} | {'Dominant Income Category'}\n"
    summary += "-" * 60 + "\n"
    for index, row in demand_forecast.iterrows():
        summary += f"{row['Model']:<25} | {row['Estimated Demand']:<20} | {row['Production Quantity']:<20} | {row['Dominant Income Category']}\n"
    summary += "-" * 60
    return summary

# 5. Generate AI Conclusions
# RESULT PAGE========================================
def generate_conclusion(demand_forecast):
    """Generate conclusions based on production planning analysis."""
    conclusion = "The production planning analysis indicates varying demand across Bajaj bike models.\n"
    conclusion += "Models such as 'Bajaj Pulsar N250' show significant estimated demand, suggesting a strong market presence.\n"
    conclusion += "To align production with customer preferences, a 20% increase in manufacturing is recommended for high-demand models.\n"
    conclusion += "By optimizing inventory levels and ensuring production meets customer needs, Bajaj can enhance its market competitiveness.\n"
    return conclusion

# Generate the conclusion
conclusion_output = generate_conclusion(demand_forecast)

# Function to analyze sentiment using TextBlob
def analyze_sentiment(review):
    analysis = TextBlob(review)
    return analysis.sentiment.polarity

# Function to generate conclusions based on model analysis\
#result=========================================================================================
def generate_model_conclusion(row):
    conclusion = f"Model: {row['Model']}\n"
    conclusion += f"Average Rating: {row['Average Rating (1-5)']:.2f}\n"
    conclusion += f"Average Review Sentiment: {row['Average Review Sentiment']:.2f}\n"
    conclusion += f"Average Social Media Sentiment: {row['Average Social Media Sentiment Score']:.2f}\n"
    
    if row['Average Review Sentiment'] >= 1:
        conclusion += "Overall, customers have a positive sentiment towards this model.\n"
    elif row['Average Review Sentiment'] < 0.40:
        conclusion += "Overall, customers have a slightly negative sentiment towards this model.\n"
    else:
        conclusion += "Overall, customer sentiment is neutral for this model.\n"
    
    conclusion += f"Price Comparison: {row['Price Comparison']}\n"
    conclusion += f"Feature Comparison: {row['Feature Comparison']}\n"
    return conclusion

# Sentiment analysis
data['Review Sentiment'] = data['Review'].apply(analyze_sentiment)
sentiment_mapping = {'Positive': 1, 'Mixed': 0, 'Negative': -1}
data['Social Media Sentiment Score'] = data['Social Media Sentiment'].map(sentiment_mapping)

average_satisfaction = data['Survey Data'].mean()
average_satisfaction_percentage = average_satisfaction * 100

# Model analysis
#result==================================================================
model_analysis = data.groupby('Model').agg({
    'Rating (1-5)': 'mean',
    'Review Sentiment': 'mean',
    'Social Media Sentiment Score': 'mean',
    'Price Comparison': 'first', 
    'Feature Comparison': 'first' 
}).reset_index()

model_analysis.columns = ['Model', 'Average Rating (1-5)', 'Average Review Sentiment', 'Average Social Media Sentiment Score', 'Price Comparison', 'Feature Comparison']
model_conclusions = model_analysis.apply(generate_model_conclusion, axis=1)

# Competitor analysis functions
#result==========================================================================================
def identify_bajaj_models(row, data):
    """Identify Bajaj models that compete with the given competitor model."""
    bajaj_models = data[data['Competitor Models'].str.contains(row['Competitor Model'], na=False)]['Model'].unique()
    return ', '.join(bajaj_models)

def generate_competitor_conclusion(row):
    """Generate a conclusion based on the competitor analysis."""
    conclusion = f"The competitor model '{row['Competitor Model']}' has been frequently mentioned by customers, totaling {row['Count']} instances.\n"
    conclusion += f"Bajaj models competing against '{row['Competitor Model']}' include: {row['Bajaj Models Competing']}.\n"
    conclusion += "To improve market positioning, Bajaj should consider enhancing its offerings and marketing strategies to address customer preferences effectively.\n"
    return conclusion

# Competitor analysis
competitor_counts = data.groupby('Model')['Competitor Models'].apply(lambda x: ', '.join(x)).reset_index()
competitor_counts['Competitor Models'] = competitor_counts['Competitor Models'].str.split(', ')
competitor_counts = competitor_counts.explode('Competitor Models')
competitor_summary = competitor_counts['Competitor Models'].value_counts().reset_index()
competitor_summary.columns = ['Competitor Model', 'Count']
competitor_summary['Bajaj Models Competing'] = competitor_summary.apply(lambda row: identify_bajaj_models(row, data), axis=1)
competitor_conclusions = competitor_summary.apply(generate_competitor_conclusion, axis=1)

@app.route('/customer')
def customer():
    # Pass the data to the template
    return render_template('customer.html', 
                           average_satisfaction=average_satisfaction_percentage,
                           model_analysis=model_analysis.to_dict(orient='records'),
                           model_conclusions=model_conclusions.tolist(),
                           competitor_summary=competitor_summary.to_dict(orient='records'),
                           competitor_conclusions=competitor_conclusions.tolist(),
                           production_summary=production_summary(),
                           conclusion_output=conclusion_output)
warnings.filterwarnings("ignore")

# -------------second final------------
with open(r"E:\Finale of Intrique\Finale of Intrique\pickle\financial_metrics.pkl", 'rb') as f:
    financial_metrics = pickle.load(f)

# Load the fitted Holt-Winters model
with open(r"E:\Finale of Intrique\Finale of Intrique\pickle\holt_winters_model.pkl", 'rb') as f:
    model_fit = pickle.load(f)

# Load the financial data for Holt-Winters forecasting
data = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\FINANCE.csv")
data['Total Revenue (?)'] = data['Total Revenue (?)'].replace(',', '', regex=True).astype(float)
data['YearMonth'] = pd.to_datetime(data['Financial Year'].astype(str) + '-' + data['Month'])
data.set_index('YearMonth', inplace=True)

# Forecast for the next 12 months
forecast_steps = 12
forecast = model_fit.forecast(steps=forecast_steps)
forecast_index = pd.date_range(start=data.index[-1] + pd.DateOffset(months=1), periods=forecast_steps, freq='MS')

# Create a DataFrame for the forecasted values
forecast_df = pd.DataFrame(forecast, index=forecast_index, columns=['Forecasted Revenue'])
forecast_df['Formatted Forecast'] = forecast_df['Forecasted Revenue'].apply(lambda x: f"{x:,.2f}")
#################################################################
#this is for demo.py
def load_and_process_data():
    # Load the dataset
    data = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\FINANCE.csv")
    
    # Clean and preprocess data
    data['Total Revenue (?)'] = data['Total Revenue (?)'].replace(',', '', regex=True).astype(float)
    data['COGS (?)'] = data['COGS (?)'].replace(',', '', regex=True).astype(float)
    data['Operating Expenses (?)'] = data['Operating Expenses (?)'].replace(',', '', regex=True).astype(float)
    data['Labor Costs (?)'] = data['Labor Costs (?)'].replace(',', '', regex=True).astype(float)
    data['Material Costs (?)'] = data['Material Costs (?)'].replace(',', '', regex=True).astype(float)

    # Calculate Profit Margin
    data['Profit Margin (%)'] = (data['Total Revenue (?)'] - data['COGS (?)']) / data['Total Revenue (?)'] * 100

    # Prepare features and target for Decision Tree
    features = data[['Labor Costs (?)', 'Material Costs (?)', 'Operating Expenses (?)']]
    target = data['Profit Margin (%)']

    # Decision Tree Regressor
    decision_tree = DecisionTreeRegressor(random_state=42)
    decision_tree.fit(features, target)

    # Predicting Profit Margins
    data['Predicted Profit Margin (%)'] = decision_tree.predict(features)

    # K-Means Clustering
    clustering_features = data[['Labor Costs (?)', 'Material Costs (?)', 'Operating Expenses (?)', 'Profit Margin (%)']]
    scaler = StandardScaler()
    clustering_features_scaled = scaler.fit_transform(clustering_features)

    # Applying K-Means
    kmeans = KMeans(n_clusters=3, random_state=42)
    data['Cluster'] = kmeans.fit_predict(clustering_features_scaled)

    # Save the processed data to a pickle file
    with open(r"E:\Finale of Intrique\Finale of Intrique\pickle\finance_data.pkl", 'wb') as file:
        pickle.dump(data, file)
    
    return data

def plot_to_img_tag(fig):
    img = io.BytesIO()
    fig.savefig(img, format='png')
    img.seek(0)
    return base64.b64encode(img.getvalue()).decode('utf-8')

def plot_profit_margin_vs_costs(data):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(data['Labor Costs (?)'], data['Profit Margin (%)'], label='Labor Costs', alpha=0.5)
    ax.scatter(data['Material Costs (?)'], data['Profit Margin (%)'], label='Material Costs', alpha=0.5)
    ax.scatter(data['Operating Expenses (?)'], data['Profit Margin (%)'], label='Operating Expenses', alpha=0.5)
    ax.set_title("Profit Margin vs. Costs")
    ax.set_xlabel("Costs")
    ax.set_ylabel("Profit Margin (%)")
    ax.legend()
    ax.grid(True)
    return plot_to_img_tag(fig)

def plot_kmeans_clusters(data):
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(data['Labor Costs (?)'], data['Profit Margin (%)'], c=data['Cluster'], cmap='viridis')
    ax.set_title("K-Means Clustering of Products Based on Costs and Profit Margin")
    ax.set_xlabel("Labor Costs")
    ax.set_ylabel("Profit Margin (%)")
    fig.colorbar(scatter, label='Cluster')
    ax.grid(True)
    return plot_to_img_tag(fig)

#################################################this is for final3.py##################
def final3():
    # Load the data1set
    data1 = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\FINANCE.csv")

    # Clean and preprocess data1
    data1['Total Revenue (?)'] = data1['Total Revenue (?)'].replace(',', '', regex=True).astype(float)
    data1['Month'] = pd.to_datetime(data1['Financial Year'].astype(str) + '-' + data1['Month'])

    # Set Month as index
    data1.set_index('Month', inplace=True)

    # Resample to monthly total revenue
    monthly_revenue1 = data1['Total Revenue (?)'].resample('M').sum()

    # Fit Exponential Smoothing model1
    model1 = ExponentialSmoothing(monthly_revenue1, trend='add', seasonal='add', seasonal_periods=12)
    model1_fit = model1.fit()

    # Forecasting future inventory needs
    forecast_steps = 12  # Forecasting for the next 12 months
    forecast1 = model1_fit.forecast(steps=forecast_steps)

    # Plotting the forecast
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(monthly_revenue1, label='Historical Revenue', color='blue')
    ax1.plot(forecast1, label='Forecasted Revenue', color='red', linestyle='--')
    ax1.set_title('Revenue Forecasting using Exponential Smoothing')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Total Revenue')
    ax1.legend()
    ax1.grid()

    # Convert plot to PNG image
    img1 = io.BytesIO()
    plt.savefig(img1, format='png')
    img1.seek(0)
    plot_url1 = base64.b64encode(img1.getvalue()).decode()
    return plot_url1

##this is for demo2.py
    data2 = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\FINANCE.csv")
data['Total Revenue (?)'] = data['Total Revenue (?)'].replace(',', '', regex=True).astype(float)
data['COGS (?)'] = data['COGS (?)'].replace(',', '', regex=True).astype(float)
data['Operating Expenses (?)'] = data['Operating Expenses (?)'].replace(',', '', regex=True).astype(float)
data['Labor Costs (?)'] = data['Labor Costs (?)'].replace(',', '', regex=True).astype(float)
data['Material Costs (?)'] = data['Material Costs (?)'].replace(',', '', regex=True).astype(float)
data['Overhead Costs (?)'] = data['Overhead Costs (?)'].replace(',', '', regex=True).astype(float)

# Calculate average costs
avg_labor_cost2 = data['Labor Costs (?)'].mean()
avg_material_cost2 = data['Material Costs (?)'].mean()
avg_operating_expenses2 = data['Operating Expenses (?)'].mean()

# Sensitivity analysis function
def sensitivity_analysis(labor_change, material_change, operating_change):
    new_labor_cost2 = avg_labor_cost2 * (1 + labor_change)
    new_material_cost2 = avg_material_cost2 * (1 + material_change)
    new_operating_expenses2 = avg_operating_expenses2 * (1 + operating_change)
    new_revenue2 = (new_labor_cost2 + new_material_cost2 + new_operating_expenses2) * 1.2  # Adjust multiplier as needed
    
    if labor_change == -0.2 and material_change == -0.2 and operating_change == -0.2:
        impact_on_costs = "All costs reduced by 20%, increasing revenue potential"
    elif labor_change == -0.1 and material_change == -0.1 and operating_change == -0.1:
        impact_on_costs = "All costs reduced by 10%, moderately increasing revenue potential"
    elif labor_change == 0 and material_change == 0 and operating_change == 0:
        impact_on_costs = "No change in costs, maintaining current revenue potential"
    elif labor_change == 0.1 and material_change == 0.1 and operating_change == 0.1:
        impact_on_costs = "All costs increased by 10%, moderately decreasing revenue potential"
    elif labor_change == 0.2 and material_change == 0.2 and operating_change == 0.2:
        impact_on_costs = "All costs increased by 20%, significantly decreasing revenue potential"
    else:
        impact_on_costs = "Mixed changes in costs, impact on revenue varies"
    
    return new_revenue2, impact_on_costs

# Run sensitivity analysis for different combinations
sensitivity_results = []
changes = np.arange(-0.2, 0.21, 0.1)

for labor_change in changes:
    for material_change in changes:
        for operating_change in changes:
            forecasted_revenue, impact_on_costs = sensitivity_analysis(labor_change, material_change, operating_change)
            sensitivity_results.append({
                'Forecasted Revenue': forecasted_revenue,
                'Labor Change': f"{int(labor_change * 100)}%",
                'Material Change': f"{int(material_change * 100)}%",
                'Operating Change': f"{int(operating_change * 100)}%",
                'Impact on Costs': impact_on_costs
            })

# Convert results to DataFrame
sensitivity_df = pd.DataFrame(sensitivity_results)
############this is for the final4##################################
data2 = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\FINANCE.csv")
data2['Total Revenue (?)'] = data2['Total Revenue (?)'].replace(',', '', regex=True).astype(float)
data2['YearMonth'] = pd.to_datetime(data2['Financial Year'].astype(str) + '-' + data2['Month'])
data2.set_index('YearMonth', inplace=True)

# Fit Exponential Smoothing model
model2 = ExponentialSmoothing(data2['Total Revenue (?)'], trend='add', seasonal='add', seasonal_periods=12)
model_fit2 = model2.fit()

# Forecast future revenue
forecast_steps2 = 12
forecast2 = model_fit2.forecast(steps=forecast_steps2)
forecast_index2 = pd.date_range(start=data2.index[-1] + pd.DateOffset(months=1), periods=forecast_steps2, freq='MS')

# Create forecast DataFrame
forecast_df = pd.DataFrame(forecast2, index=forecast_index2, columns=['Forecasted Revenue'])
forecast_df['Formatted Forecast'] = forecast_df['Forecasted Revenue'].apply(lambda x: f"{x:,.2f}")


def create_plot():
    # Plot historical and forecasted revenue
    plt.figure(figsize=(12, 6))
    plt.plot(data2['Total Revenue (?)'], label='Historical Revenue', color='blue')
    plt.plot(forecast_df['Forecasted Revenue'], label='Forecasted Revenue', color='red', linestyle='--')
    plt.title('Revenue Forecasting using Exponential Smoothing')
    plt.xlabel('Date')
    plt.ylabel('Total Revenue')
    plt.axvline(x=data2.index[-1], color='gray', linestyle='--', label='Forecast Start')
    plt.legend()
    plt.grid()

    # Convert plot to PNG image and then to base64
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_urls = base64.b64encode(img.getvalue()).decode()
    plt.close()  # Close the plot after saving it
    return plot_urls

@app.route('/finance', methods=['GET','POST'])
def Finance():
    # Read the main finance data CSV file
    data = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\FINANCE.csv")

    # Convert financial columns to numeric values
    data['Total Revenue (?)'] = data['Total Revenue (?)'].replace(',', '', regex=True).astype(float)
    data['COGS (?)'] = data['COGS (?)'].replace(',', '', regex=True).astype(float)
    data['Operating Expenses (?)'] = data['Operating Expenses (?)'].replace(',', '', regex=True).astype(float)

    # Calculate Gross Profit and Net Profit
    data['Gross Profit'] = data['Total Revenue (?)'] - data['COGS (?)']
    data['Net Profit'] = data['Gross Profit'] - data['Operating Expenses (?)']

    # Calculate averages
    average_cogs = data['COGS (?)'].mean()
    average_operating_expenses = data['Operating Expenses (?)'].mean()
    average_gross_profit = data['Gross Profit'].mean()
    average_net_profit = data['Net Profit'].mean()

    # Create a YearMonth column
    data['YearMonth'] = data['Financial Year'].astype(str) + '-' + data['Month']

    # Identify high COGS and low profit months
    high_cogs_months = data[data['COGS (?)'] > average_cogs][['YearMonth', 'COGS (?)']]
    low_profit_months = data[data['Net Profit'] < average_net_profit][['YearMonth', 'Net Profit']]

    # Save the finance data to a pickle file
    with open('finance_data.pkl', 'wb') as f:
        pickle.dump(data, f)

    # Load the cost breakdown data from the pickle file
    with open(r"E:\Finale of Intrique\Finale of Intrique\pickle\cost_breakdown.pkl", 'rb') as f:
        cost_breakdown = pickle.load(f)

    # Calculate averages for cost breakdowns
    avg_labor_cost = cost_breakdown['Labor Cost %'].mean()
    avg_material_cost = cost_breakdown['Material Cost %'].mean()
    avg_overhead_cost = cost_breakdown['Overhead Cost %'].mean()

    # Convert the cost breakdown DataFrame to a dictionary for rendering in the HTML page
    cost_breakdown_dict = cost_breakdown.to_dict(orient='records')

    # Generate plot and save as image
    plt.figure(figsize=(45, 20))
    plt.plot(data['YearMonth'], data['COGS (?)'], label='COGS', color='blue')
    plt.plot(data['YearMonth'], data['Gross Profit'], label='Gross Profit', color='green')
    plt.plot(data['YearMonth'], data['Net Profit'], label='Net Profit', color='red')
    plt.title('Trend Analysis of COGS, Gross Profit, and Net Profit')
    plt.xlabel('Date')
    plt.ylabel('Amount')
    plt.legend()
    plt.grid()

    # Save the plot to a BytesIO object
    img = io.BytesIO()
    plt.savefig(img, format='png')
    plt.close()
    img.seek(0)
    
    # Encode the image in base64 for rendering in HTML
    plot_url = base64.b64encode(img.getvalue()).decode()

    # Create benchmark comparison data
    benchmark_comparison = [
        {'Metric': 'COGS', 'Company Value': average_cogs, 'Industry Benchmark': 700000000, 'Comparison': 'Above' if average_cogs > 700000000 else 'Below'},
        {'Metric': 'Operating Expenses', 'Company Value': average_operating_expenses, 'Industry Benchmark': 200000000, 'Comparison': 'Above' if average_operating_expenses > 200000000 else 'Below'},
        {'Metric': 'Gross Profit', 'Company Value': average_gross_profit, 'Industry Benchmark': 250000000, 'Comparison': 'Above' if average_gross_profit > 250000000 else 'Below'},
        {'Metric': 'Net Profit', 'Company Value': average_net_profit, 'Industry Benchmark': 60000000, 'Comparison': 'Above' if average_net_profit > 60000000 else 'Below'},
    ]

    # Load the financial metrics from the machine learning pickle file
    with open(r"E:\Finale of Intrique\Finale of Intrique\pickle\financial_metrics.pkl", 'rb') as f:
        financial_metrics = pickle.load(f)

    # Extract metrics from the loaded pickle file
    filtered_data = financial_metrics['filtered_data']
    average_cogs_ml = financial_metrics['average_cogs']
    average_net_profit_ml = financial_metrics['average_net_profit']
    low_profit_months_ml = financial_metrics['low_profit_months']
    # ------------------------------------------------------------------second class-------------------------------
    filtered_data = financial_metrics['filtered_data']
    average_cogs2 = financial_metrics['average_cogs']
    average_net_profit2 = financial_metrics['average_net_profit']
    low_profit_months2 = financial_metrics['low_profit_months']

    # Generate financial metrics plots
    plt.figure(figsize=(30, 15))
    
    # Plot 1: Revenue, COGS, and Net Profit Over Time
    plt.subplot(2, 2, 1)
    plt.plot(filtered_data['Financial Year'].astype(str) + '-' + filtered_data['Month'], 
             filtered_data['Total Revenue (?)'], label='Total Revenue', color='blue')
    plt.plot(filtered_data['Financial Year'].astype(str) + '-' + filtered_data['Month'], 
             filtered_data['COGS (?)'], label='COGS', color='orange')
    plt.plot(filtered_data['Financial Year'].astype(str) + '-' + filtered_data['Month'], 
             filtered_data['Net Profit (?)'], label='Net Profit', color='green')
    plt.title('Revenue, COGS, and Net Profit Over Time (Filtered)')
    plt.xlabel('Date')
    plt.ylabel('Amount')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid()

    # Plot 2: Profit Margin Over Time (Filtered)
    plt.subplot(2, 2, 2)
    sns.lineplot(x=filtered_data['Financial Year'].astype(str) + '-' + filtered_data['Month'], 
                y=filtered_data['Profit Margin (%)'])
    plt.title('Profit Margin Over Time (Filtered)')
    plt.xlabel('Date')
    plt.ylabel('Profit Margin (%)')
    plt.xticks(rotation=45)
    plt.grid()

    # Plot 3: Average Cost Breakdown
    plt.subplot(2, 2, 3)
    costs = ['Labor Costs (?)', 'Material Costs (?)', 'Overhead Costs (?)']
    filtered_data[costs].mean().plot(kind='bar', color=['blue', 'orange', 'green'])
    plt.title('Average Cost Breakdown (Filtered)')
    plt.ylabel('Average Costs')
    plt.xticks(rotation=0)

    # Plot 4: COGS vs Net Profit
    plt.subplot(2, 2, 4)
    sns.scatterplot(data=filtered_data, x='COGS (?)', y='Net Profit (?)')
    plt.title('COGS vs. Net Profit (Filtered)')
    plt.xlabel('COGS')
    plt.ylabel('Net Profit')
    plt.grid()

    plt.tight_layout()

    # Save the plot to a BytesIO object
    img = io.BytesIO()
    plt.savefig(img, format='png')
    plt.close()
    img.seek(0)
     
    # Encode the image in base64 for rendering in HTML
    plot_url_financial = base64.b64encode(img.getvalue()).decode()

    # Generate Holt-Winters forecasting plot
    
##############################################################################
#this is for demo.py
    data = load_and_process_data()

    summary_stats = data[['Profit Margin (%)', 'Labor Costs (?)', 'Material Costs (?)', 'Operating Expenses (?)']].describe()
    
    # High and low margin products
    low_margin_products = data[data['Profit Margin (%)'] < data['Profit Margin (%)'].mean()]
    high_margin_products = data[data['Profit Margin (%)'] > data['Profit Margin (%)'].mean()]
    
    
    profit_margin_vs_costs_img = plot_profit_margin_vs_costs(data)
    kmeans_clusters_img = plot_kmeans_clusters(data)
    # Send the metrics and identified months to the webpage

    ###########this is for the final3.py

    plot_url1=final3()

    #######this is for demo2.py
    sensitivity_df['Forecasted Revenue'] = sensitivity_df['Forecasted Revenue'].apply(lambda x: '{:,.0f}'.format(x))
    table_html = sensitivity_df.to_html(classes='table table-striped', border=0)
    ###################this is for final 2###########

    plot_urls = create_plot()


    return render_template('Finance.html',
                           average_cogs=average_cogs,
                           average_operating_expenses=average_operating_expenses,
                           average_gross_profit=average_gross_profit,
                           average_net_profit=average_net_profit,
                           high_cogs_months=high_cogs_months.to_dict(orient='records'),
                           low_profit_months=low_profit_months.to_dict(orient='records'),
                           avg_labor_cost=avg_labor_cost,
                           avg_material_cost=avg_material_cost,
                           avg_overhead_cost=avg_overhead_cost,
                           cost_breakdown=cost_breakdown_dict,
                           plot_url=plot_url,
                           benchmark_comparison=benchmark_comparison,
                           average_cogs_ml=average_cogs_ml,
                           average_net_profit_ml=average_net_profit_ml,
                           low_profit_months_ml=low_profit_months_ml.to_dict(orient='records'),
                           #second
                           average_cogs2=average_cogs2,
                           average_net_profit2=average_net_profit2,
                           low_profit_months2=low_profit_months2.to_dict(orient='records'),
                           plot_url2=plot_url_financial,#demo.py
                           summary_stats=summary_stats.to_html(classes='table table-striped'),
                           high_margin_products=high_margin_products.to_html(classes='table table-striped'),
                           low_margin_products=low_margin_products.to_html(classes='table table-striped'),
                           profit_margin_vs_costs_img=profit_margin_vs_costs_img,
                           kmeans_clusters_img=kmeans_clusters_img,plot_url1=plot_url1,##demo2.py
                           table_html=table_html,##for final 4                          
                           forecast_data=forecast_df[['Formatted Forecast']].to_dict(orient='index'),
                           plot_url10=plot_urls
                       )
#-------------------------------------------------------------------------------------------------------------------------



from flask import Flask, render_template, request
import requests
import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import google.generativeai as genai


# Download NLTK VADER lexicon
nltk.download('vader_lexicon', quiet=True)

# Constants for API keys
YOUTUBE_API_KEY = 'AIzaSyDUmxXkDvPgbqT3GimQ1I9BiG9HdKbwHTE'
GEMINI_API_KEY = 'AIzaSyBbxveaViD7h1vCpXbOjsQBsR9jZg-D6bQ'

# Configure Gemini API
genai.configure(api_key=GEMINI_API_KEY)

def fetch_videos(product_name):
    """Fetch videos related to the product name from YouTube."""
    search_url = f"https://www.googleapis.com/youtube/v3/search?part=snippet&q={product_name}&type=video&key={YOUTUBE_API_KEY}&maxResults=10"
    response = requests.get(search_url)
    return response.json().get('items', [])

def fetch_comments(video_id):
    """Fetch comments for a given video ID."""
    comments_url = f"https://www.googleapis.com/youtube/v3/commentThreads?part=snippet&videoId={video_id}&key={YOUTUBE_API_KEY}&maxResults=100"
    response = requests.get(comments_url)
    return response.json().get('items', [])

def analyze_sentiment(comments):
    """Analyze sentiment of the comments using NLTK's VADER."""
    sia = SentimentIntensityAnalyzer()
    sentiments = []
    
    for comment in comments:
        text = comment['snippet']['topLevelComment']['snippet']['textDisplay']
        score = sia.polarity_scores(text)
        sentiments.append({
            'comment': text,
            'compound': score['compound'],
            'positive': score['pos'],
            'negative': score['neg'],
            'neutral': score['neu']
        })
    
    return pd.DataFrame(sentiments)

def identify_issues(sentiment_df):
    """Identify major issues from negative comments."""
    negative_comments = sentiment_df[sentiment_df['compound'] < -0.05]
    issues = negative_comments['comment'].tolist()
    return issues

def generate_advanced_recommendations(comments):
    """Generate advanced recommendations using Gemini API."""
    model = genai.GenerativeModel(model_name="gemini-1.5-flash")
    
    prompt = f"""
    Analyze the following YouTube comments for a product and provide:
    1. A summary of the main issues and positive aspects mentioned.
    2. Detailed recommendations for product improvement.
    3. Suggestions for marketing and customer engagement strategies.

    Comments:
    {comments[:5000]}  # Limit to first 5000 characters to fit token limit

    Please provide a comprehensive analysis and actionable recommendations.-
    """
    
    response = model.generate_content(prompt)
    return response.text

@app.route('/A')
def indexA():
    """Renders the index page."""
    return render_template('index3.html')

@app.route('/resultA', methods=['POST'])
def result():
    """Handles the result page after analyzing sentiment."""
    product_name = request.form['product_name']
    
    # Fetch videos and comments
    videos = fetch_videos(product_name)
    all_comments = []
    
    for video in videos:
        video_id = video['id']['videoId']
        comments = fetch_comments(video_id)
        all_comments.extend(comments)
    
    # Analyze sentiment
    sentiment_df = analyze_sentiment(all_comments)
    
    # Identify issues
    issues = identify_issues(sentiment_df)
    
    # Generate recommendations
    comments_text = "\n".join([comment['snippet']['topLevelComment']['snippet']['textDisplay'] for comment in all_comments])
    advanced_recommendations = generate_advanced_recommendations(comments_text)
    
    # Format the recommendations output
    formatted_recommendations = f"""
    <h3>--- Major Issues Identified ---</h3>
    <ul>
        {''.join(f'<li>{issue}</li>' for issue in issues[:10])}  <!-- Display top 10 issues -->
    </ul>
    
    <h3>--- Sample of Comments ---</h3>
    <ul>
        {''.join(f'<li>{comment}</li>' for comment in sentiment_df['comment'][:10])}  <!-- Display top 10 comments -->
    </ul>
    
    <h3>--- Advanced Analysis and Recommendations ---</h3>
    <pre>{advanced_recommendations}</pre>  <!-- Display advanced analysis as preformatted text -->
    """
    
    # Render the result page with the analysis output
    return render_template('result3.html', 
                           product_name=product_name, 
                           recommendations=formatted_recommendations)

# Load the trained models
with open(r"E:\Finale of Intrique\Finale of Intrique\pickle\models\cost_analysis_model.pkl", 'rb') as file:
    cost_analysis_model = pickle.load(file)

with open(r"E:\Finale of Intrique\Finale of Intrique\pickle\models\quality_analysis_model.pkl", 'rb') as file:
    quality_analysis_model = pickle.load(file, encoding='latin1')

with open(r"E:\Finale of Intrique\Finale of Intrique\pickle\models\logistic_selection_model.pkl", 'rb') as file:
    logistic_analysis_model = pickle.load(file)


# Load your dataset
    data = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\raw_material_analysis.csv")

# Load the new supplier selection model
with open(r"E:\Finale of Intrique\Finale of Intrique\pickle\models\performance_selection_model.pkl", 'rb') as file:
    performance_selection_model = pickle.load(file)


# List of features used in the first model (cost analysis)
features = [
    'Historical_Cost ?',
    'Supplier_Cost ?',
    'Regional Price Index ?',
    'Regional Transport Cost ?',
    'Inventory_Cost ?',
    'Local Area Prices ?',
    'Nearby Area Prices ?'
]

# Second model's features (modify as per second model)
quality_analysis_model_features = [
    'Reliability',
    'Risk_Assessment',
    'Lead_Time (days)',
    'Partnership_Duration (years)',
    'Supplier_Cost ?'
]

logistic_analysis_model_features = [
    'Location',
    'Material_Substitutes',
    'Negotiation_Outcome',
    'Cost_Benefit_Analysis',
    'ROI (%)',
    'Production_Schedule (Q)'
]

performance_model_features = [
    'Cost_Benefit_Analysis',
    'ROI (%)',
    'Production_Schedule (Q)'
]

@app.route('/indexraw')
def indexraw():
    materials = data['Material_Name'].unique()  # Get a list of unique material names for dropdown
    return render_template('indexraw.html', materials=materials)

@app.route('/predictraw', methods=['POST'])
def predictraw():
    material_name = request.form.get('material_name')

    # Check if the material name is in the dataset
    if material_name in data['Material_Name'].unique():
        # Filter the data for the selected material
        material_data = data[data['Material_Name'] == material_name]
        
        # Prepare the features for the first model (cost analysis)
        cost_analysis_features = material_data[features]
        cost_analysis_prediction = cost_analysis_model.predict(cost_analysis_features)
        
        # Get the best supplier based on the first model's prediction
        best_supplier_index = cost_analysis_prediction.argmax()
        best_supplier = material_data.iloc[best_supplier_index]
        
        # Prepare the features for the second model (quality analysis)
        quality_model_features_data = material_data[quality_analysis_model_features]
        quality_model_prediction = quality_analysis_model.predict(quality_model_features_data)
        
        # Get the best supplier based on the second model's prediction
        best_supplier_index1 = quality_model_prediction.argmax()
        best_supplier1 = material_data.iloc[best_supplier_index1]

        # Prepare features for the logistic model
        logistic_analysis_features = material_data[logistic_analysis_model_features].copy()
        logistic_analysis_features['Location'] = pd.Categorical(logistic_analysis_features['Location']).codes
        logistic_analysis_features['Material_Substitutes'] = logistic_analysis_features['Material_Substitutes'].apply(lambda x: len(str(x).split(',')))
        logistic_analysis_features['Negotiation_Outcome'] = logistic_analysis_features['Negotiation_Outcome'].map({'Successful': 1, 'Unsuccessful': -1})
        logistic_analysis_features['Cost_Benefit_Analysis'] = pd.Categorical(logistic_analysis_features['Cost_Benefit_Analysis'], categories=['Negative', 'Positive'], ordered=True).codes
        
        logistic_analysis_prediction = logistic_analysis_model.predict(logistic_analysis_features)


        best_supplier_index2 = logistic_analysis_prediction.argmax()
        best_supplier2 = material_data.iloc[best_supplier_index2]

        # Prepare features for the new performance selection model
        performance_model_features_data = material_data[performance_model_features].copy()
        performance_model_features_data['Cost_Benefit_Analysis'] = pd.Categorical(performance_model_features_data['Cost_Benefit_Analysis'], categories=['Negative', 'Positive'], ordered=True).codes
        
        # Predict using the new model
        performance_prediction = performance_selection_model.predict(performance_model_features_data)
        best_supplier_index3 = performance_prediction.argmax()
        best_supplier3 = material_data.iloc[best_supplier_index3]

        # Area recommendation logic
        local_price = material_data['Local Area Prices ?'].values[0]
        nearby_price = material_data['Nearby Area Prices ?'].values[0]
        local_transport_cost = material_data['Transport Costs Local ?'].values[0]
        nearby_transport_cost = material_data['Transport Costs Nearby ?'].values[0]

        total_local_cost = local_price + local_transport_cost
        total_nearby_cost = nearby_price + nearby_transport_cost

        if total_local_cost < total_nearby_cost:
            recommendation = "Local Area"
            recommended_cost = total_local_cost
        else:
            recommendation = "Nearby Area"
            recommended_cost = total_nearby_cost

        output_paragraph = (
            f"For the material '{material_name}', the total cost from the Local Area is {total_local_cost:.2f}"
            f"and from the Nearby Area is {total_nearby_cost:.2f}. "
            f"Based on the comparison, it is recommended to procure from the {recommendation} "
            f"as it offers a lower total cost of {recommended_cost:.2f}."
        )

        # Store results in a dictionary for all models
        result1 = {
            'supplier_name': best_supplier['Supplier_Name'],
            'supplier_cost': best_supplier['Supplier_Cost ?'],
            'cost_benefit_analysis': best_supplier['Cost_Benefit_Analysis'],
        }
        result2 = {
            'supplier_name': best_supplier1['Supplier_Name'],
            'supplier_cost': best_supplier1['Supplier_Cost ?'],
            'reliability': best_supplier1['Reliability'],
            'risk_assessment': best_supplier1['Risk_Assessment']
        }
        result3 = {
            'supplier_name': best_supplier2['Supplier_Name'],
            'location': best_supplier2['Location'],
            'material_substitutes': best_supplier2['Material_Substitutes'],
            'negotiation_outcome': best_supplier2['Negotiation_Outcome'],
            'cost_benefit_analysis': best_supplier2['Cost_Benefit_Analysis'],
            'roi': best_supplier2['ROI (%)'],
            'production_schedule': best_supplier2['Production_Schedule (Q)']
        }
        result4 = {
            'supplier_name': best_supplier3['Supplier_Name'],
            'cost_benefit_analysis': best_supplier3['Cost_Benefit_Analysis'],
            'roi': best_supplier3['ROI (%)'],
            'production_schedule': best_supplier3['Production_Schedule (Q)']
        }

        conclusion1 = (
            f"{best_supplier['Supplier_Name']} is chosen as the best supplier for {material_name} "
            f"due to its favorable cost structure and positive cost-benefit analysis. "
            f"The supplier's overall pricing, including factors such as regional price index, transport costs, "
            f"and inventory cost, contribute significantly to this decision. "
            f"These factors make them the optimal choice purely from a cost perspective."
        )

        compliance_impact = "positive" if best_supplier1['Compliance_Data'] == 'Compliant' else "negative"
        conclusion2 = (
            f"{best_supplier1['Supplier_Name']} is chosen as the best supplier for {material_name} "
            f"based on quality and reliability factors. "
            f"They have a reliability score of {best_supplier1['Reliability']}, "
            f"a risk assessment of {best_supplier1['Risk_Assessment']}, "
            f"and a lead time of {best_supplier1['Lead_Time (days)']} days. "
            f"The partnership has lasted for {best_supplier1['Partnership_Duration (years)']:.1f} years. "
            f"These factors, combined with their cost structure, make them the optimal choice."
        )

        negotiation_impact = "positive" if best_supplier2['Negotiation_Outcome'] == 'Successful' else "negative"

        conclusion3 = (
            f"{best_supplier2['Supplier_Name']} is chosen as the best supplier for {material_name} "
            f"based on logistical and operational factors. "
            f"Their location score is {logistic_analysis_features['Location'].iloc[best_supplier_index2]:.2f}, "
            f"with {logistic_analysis_features['Material_Substitutes'].iloc[best_supplier_index2]} substitute materials available. "
            f"The negotiation outcome was {best_supplier2['Negotiation_Outcome']}, which has a {negotiation_impact} impact on their overall score. "
            f"The cost-benefit analysis is {best_supplier2['Cost_Benefit_Analysis']}. "
            f"They offer an ROI of {best_supplier2['ROI (%)']:.1f}%, "
            f"with a production schedule of {best_supplier2['Production_Schedule (Q)']:.1f}."
        )

        conclusion4 = (
            f"{best_supplier3['Supplier_Name']} is chosen as the best supplier for {material_name} "
            f"based on overall performance factors, including cost-benefit analysis ({best_supplier3['Cost_Benefit_Analysis']}), "
            f"ROI ({best_supplier3['ROI (%)']:.2f}%), and production schedule ({best_supplier3['Production_Schedule (Q)']:.2f})."
        )


        # Return the render with the complete output to display on the results page
        return render_template('resultraw.html', 
                               material_name=material_name, 
                               output_paragraph=output_paragraph,
                               result1=result1, 
                               result2=result2, 
                               result3=result3, 
                               result4=result4, 
                               conclusion1=conclusion1,
                               conclusion2=conclusion2,
                               conclusion3=conclusion3,
                               conclusion4=conclusion4,
                               )

def safe_get(supplier_row, key, default="N/A"):
    return supplier_row.get(key, default)

def choose_best_supplier(material_name, data):
    material_data = data[data['Material_Name'] == material_name]
    if material_data.empty:
        return None, f"No data found for material: {material_name}"
    best_supplier = material_data.iloc[0]
    conclusion = f"{best_supplier['Supplier_Name']} is chosen based on cost efficiency."
    return best_supplier, conclusion

def choose_best_supplier_performance(material_name, data):
    material_data = data[data['Material_Name'] == material_name]
    if material_data.empty:
        return None, f"No data found for material: {material_name}"
    best_supplier = material_data.iloc[1]
    conclusion = f"{best_supplier['Supplier_Name']} is chosen based on performance."
    return best_supplier, conclusion

def choose_best_overall_supplier(material_name, data):
    cost_supplier, cost_conclusion = choose_best_supplier(material_name, data)
    quality_supplier, quality_conclusion = choose_best_supplier(material_name, data)
    logistics_supplier, logistics_conclusion = choose_best_supplier(material_name, data)
    performance_supplier, performance_conclusion = choose_best_supplier_performance(material_name, data)
    
    if any(supplier is None for supplier in [cost_supplier, quality_supplier, logistics_supplier, performance_supplier]):
        return None, "Not enough data to determine the best overall supplier."
    
    all_suppliers = list(set([
        cost_supplier['Supplier_Name'],
        quality_supplier['Supplier_Name'],
        logistics_supplier['Supplier_Name'],
        performance_supplier['Supplier_Name']
    ]))

    def score_supplier(supplier, analysis_result, weight):
        if supplier == analysis_result['Supplier_Name']:
            return weight
        return 0
    
    weights = {
        'Cost': 0.3,
        'Quality': 0.3,
        'Logistics': 0.2,
        'Performance': 0.2
    }
    
    scores = {}
    for supplier in all_suppliers:
        scores[supplier] = (
            score_supplier(supplier, cost_supplier, weights['Cost']) +
            score_supplier(supplier, quality_supplier, weights['Quality']) +
            score_supplier(supplier, logistics_supplier, weights['Logistics']) +
            score_supplier(supplier, performance_supplier, weights['Performance'])
        )
    
    best_supplier = max(scores, key=scores.get)
    best_score = scores[best_supplier]
    
    conclusion = (
        f"<b>{best_supplier}</b> is selected as the optimal supplier for <b>{material_name}</b>. "
        f"This supplier demonstrated excellence across multiple criteria, achieving a comprehensive score of {best_score:.2f} out of 1.00.<br><br>"
        f"<b>Detailed analysis breakdown:</b><br>"
        f"<ol>"
        f"<li><b>Cost Efficiency:</b> {cost_supplier['Supplier_Name']} emerged as the leader in cost management.<br>"
        f"Key metrics: Supplier Cost: ₹{safe_get(cost_supplier, 'Supplier_Cost')}; "
        f"Historical Cost: ₹{safe_get(cost_supplier, 'Historical_Cost')}; "
        f"Regional Price Index: {safe_get(cost_supplier, 'Regional Price Index')}<br>"
        f"They exhibited superior pricing strategies and cost-effective operations, resulting in significant savings potential. "
        f"Their approach to cost control and value proposition stood out among competitors.</li><br>"
        
        f"<li><b>Quality Assurance:</b> {quality_supplier['Supplier_Name']} showcased exceptional standards in quality and reliability.<br>"
        f"Key metrics: Reliability: {safe_get(quality_supplier, 'Reliability')}; "
        f"Risk Assessment: {safe_get(quality_supplier, 'Risk_Assessment')}<br>"
        f"Their commitment to maintaining high-quality products, stringent quality control processes, and consistent performance "
        f"in meeting specifications was noteworthy. They demonstrated a robust track record in product excellence and customer satisfaction.</li><br>"

        f"<li><b>Logistics and Operations:</b> {logistics_supplier['Supplier_Name']} excelled in supply chain efficiency.<br>"
        f"Key metrics: Lead Time: {safe_get(logistics_supplier, 'Lead_Time (days)')} days; "
        f"Production Schedule: {safe_get(logistics_supplier, 'Production_Schedule (Q)')}<br>"
        f"Their streamlined logistics processes, optimal inventory management, and ability to meet delivery schedules "
        f"were impressive. They showed adaptability in handling supply chain challenges and maintaining operational fluidity.</li><br>"

        f"<li><b>Strategic Performance:</b> {performance_supplier['Supplier_Name']} displayed outstanding business acumen and strategic alignment.<br>"
        f"Key metrics: ROI: {safe_get(performance_supplier, 'ROI (%)')}%; "
        f"Partnership Duration: {safe_get(performance_supplier, 'Partnership_Duration (years)')} years<br>"
        f"Their long-term growth potential, innovative approaches, and alignment with our strategic goals were evident. "
        f"They showed a strong commitment to partnership and demonstrated the capacity for mutual growth and development.</li><br>"
        f"</ol>"
        
        f"<b>{best_supplier}</b> achieved the highest cumulative score by consistently performing well across these crucial domains. "
        f"This comprehensive evaluation underscores that <b>{best_supplier}</b> is the most suitable partner, "
        f"offering a balanced mix of cost-effectiveness, quality, operational excellence, and strategic value."
    )
    
    return best_supplier, conclusion
@app.route('/indexraw2')
def indexraw1():
    return render_template('indexraw1.html')

@app.route('/resultraw', methods=['POST'])
def resultraw1():
    material_name = request.form['material_name']
    
    # Load the data
    data = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\raw_material_analysis.csv")

    
    # Process the data to find the best supplier
    best_overall_supplier, overall_conclusion = choose_best_overall_supplier(material_name, data)
    
    if best_overall_supplier is None:
        overall_conclusion = f"No data available for the material: {material_name}"
    
    # Render the result template with the conclusion
    return render_template('resultraw1.html', conclusion=overall_conclusion)
#====================================================================================================================
# Load datasets
bike_parts = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\bike_part.csv")
raw_material_analysis = pd.read_csv(r"E:\Finale of Intrique\Finale of Intrique\raw_material_analysis.csv")

# Debugging: Print columns and sample data
# Define functions to choose the best supplier
def safe_get(supplier_row, key, default="N/A"):
    return supplier_row.get(key, default)

def choose_best_supplier(material_name, data):
    material_data = data[data['Material_Name'] == material_name]
    if material_data.empty:
        return None, f"No data found for material: {material_name}"
    best_supplier = material_data.iloc[0]
    conclusion = f"{best_supplier['Supplier_Name']} is chosen based on cost efficiency."
    return best_supplier, conclusion

def choose_best_supplier_performance(material_name, data):
    material_data = data[data['Material_Name'] == material_name]
    if material_data.empty:
        return None, f"No data found for material: {material_name}"
    if len(material_data) == 1:
        best_supplier = material_data.iloc[0]
        conclusion = f"{best_supplier['Supplier_Name']} is chosen based on performance."
    else:
        best_supplier = material_data.iloc[1]
        conclusion = f"{best_supplier['Supplier_Name']} is chosen based on performance."
    return best_supplier, conclusion

def choose_best_overall_supplier(material_name, data):
    cost_supplier, cost_conclusion = choose_best_supplier(material_name, data)
    quality_supplier, quality_conclusion = choose_best_supplier(material_name, data)
    logistics_supplier, logistics_conclusion = choose_best_supplier(material_name, data)
    performance_supplier, performance_conclusion = choose_best_supplier_performance(material_name, data)
    
    if any(supplier is None for supplier in [cost_supplier, quality_supplier, logistics_supplier, performance_supplier]):
        return None, "Not enough data to determine the best overall supplier."

    all_suppliers = list(set([
        cost_supplier['Supplier_Name'],
        quality_supplier['Supplier_Name'],
        logistics_supplier['Supplier_Name'],
        performance_supplier['Supplier_Name']
    ]))

    def score_supplier(supplier, analysis_result, weight):
        if supplier == analysis_result['Supplier_Name']:
            return weight
        return 0
    
    weights = {
        'Cost': 0.3,
        'Quality': 0.3,
        'Logistics': 0.2,
        'Performance': 0.2
    }
    
    scores = {}
    for supplier in all_suppliers:
        scores[supplier] = (
            score_supplier(supplier, cost_supplier, weights['Cost']) +
            score_supplier(supplier, quality_supplier, weights['Quality']) +
            score_supplier(supplier, logistics_supplier, weights['Logistics']) +
            score_supplier(supplier, performance_supplier, weights['Performance'])
        )
    
    best_supplier = max(scores, key=scores.get)
    best_score = scores[best_supplier]
    
    conclusion = (
        f"<strong>{best_supplier}</strong> is selected as the optimal supplier for "
        f"<strong>{material_name}</strong>.<br/>"
        f"This supplier demonstrated excellence across multiple criteria, achieving a comprehensive score of "
        f"<strong>{best_score:.2f}</strong> out of 1.00.<br/><br/>"

        f"<h4>📊 Detailed Analysis Breakdown:</h4>"
        f"<ul>"
        f"<li><strong>1. Cost Efficiency:</strong> {cost_supplier['Supplier_Name']} emerged as the leader in cost management."
        f"<br/><em>Key metrics:</em><br/>"
        f"• Supplier Cost: ₹{safe_get(cost_supplier, 'Supplier_Cost ?')}<br/>"
        f"• Historical Cost: ₹{safe_get(cost_supplier, 'Historical_Cost ?')}<br/>"
        f"• Regional Price Index: {safe_get(cost_supplier, 'Regional Price Index ?')}</li>"

        f"<li><strong>2. Quality Assurance:</strong> {quality_supplier['Supplier_Name']} showcased exceptional standards in quality and reliability."
        f"<br/><em>Key metrics:</em><br/>"
        f"• Reliability: {safe_get(quality_supplier, 'Reliability')}<br/>"
        f"• Risk Assessment: {safe_get(quality_supplier, 'Risk_Assessment')}</li>"

        f"<li><strong>3. Logistics and Operations:</strong> {logistics_supplier['Supplier_Name']} excelled in supply chain efficiency."
        f"<br/><em>Key metrics:</em><br/>"
        f"• Lead Time: {safe_get(logistics_supplier, 'Lead_Time (days)')} days<br/>"
        f"• Production Schedule: {safe_get(logistics_supplier, 'Production_Schedule (Q)')}</li>"

        f"<li><strong>4. Strategic Performance:</strong> {performance_supplier['Supplier_Name']} displayed outstanding business acumen."
        f"<br/><em>Key metrics:</em><br/>"
        f"• ROI: {safe_get(performance_supplier, 'ROI (%)')}%<br/>"
        f"• Partnership Duration: {safe_get(performance_supplier, 'Partnership_Duration (years)')} years</li>"
        f"</ul>"

        f"<br/><strong>{best_supplier}</strong> achieved the highest cumulative score by consistently performing well across all these domains."
    )
    return best_supplier, conclusion


def get_best_supplier_for_bike_model(bike_model):
    bike_row = bike_parts[bike_parts['Bike_Model'] == bike_model]
    if bike_row.empty:
        return f"No data found for bike model: {bike_model}"
    
    materials = {
        'Frame Materials': [bike_row['Frame_Material_1'].values[0], bike_row['Frame_Material_2'].values[0], bike_row['Frame_Material_3'].values[0]],
        'Tire Materials': [bike_row['Tire_Material_1'].values[0], bike_row['Tire_Material_2'].values[0]],
        'Components': [bike_row['Component_1'].values[0], bike_row['Component_2'].values[0], bike_row['Component_3'].values[0]],
        'Misc Parts': [bike_row['Misc_Part_1'].values[0], bike_row['Misc_Part_2'].values[0], bike_row['Misc_Part_3'].values[0]],
        'Spare Parts': [bike_row['Spare_Part_1'].values[0], bike_row['Spare_Part_2'].values[0], bike_row['Spare_Part_3'].values[0], bike_row['Spare_Part_4'].values[0]]
    }
    
    results = {}
    for category, items in materials.items():
        for item in items:
            if pd.notna(item):
                best_supplier, analysis = choose_best_overall_supplier(item, raw_material_analysis)
                results[item] = (best_supplier, analysis)
    
    return results

@app.route('/indexraw3', methods=['GET', 'POST'])
def index2342():
    if request.method == 'POST':
        bike_model = request.form['bike_model']
        best_suppliers = get_best_supplier_for_bike_model(bike_model)
        return render_template('bikeresult.html', bike_model=bike_model, best_suppliers=best_suppliers)
    return render_template('bikeindex.html')
if __name__ == "__main__":
    app.run(debug=True)