import dash
from dash import dcc, html
import plotly.express as px
from prophet import Prophet
import pickle
import pandas as pd

app = dash.Dash(__name__, title="Superstore Sales Forecast")

# Load the trained Prophet model (you saved this on Day 4)
with open('prophet_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Generate fresh forecast (next 12 months so you can see more)
future = model.make_future_dataframe(periods=12, freq='ME')
forecast = model.predict(future)

# Plot everything: historical + forecast
fig = px.line(forecast, x='ds', y=['yhat', 'yhat_lower', 'yhat_upper'],
              title='Superstore Monthly Sales Forecast',
              labels={'ds': 'Date', 'yhat': 'Forecast'})

fig.add_scatter(x=forecast['ds'], y=forecast['yhat'], mode='lines', name='Forecast',
                line=dict(color='#00CC96', width=3))

fig.update_layout(
    hovermode='x unified',
    template='plotly_white',
    height=600
)

app.layout = html.Div([
    html.H1("Retail Sales Forecasting Dashboard", style={'textAlign': 'center'}),
    html.P("Next month predicted sales: ${:,.0f}".format(
        forecast['yhat'].iloc[-1]), style={'textAlign': 'center', 'fontSize': 24}),
    dcc.Graph(figure=fig)
])

if __name__ == '__main__':
    app.run(debug=True, port=8050)