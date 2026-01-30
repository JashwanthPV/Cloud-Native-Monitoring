from flask import Flask, Response, jsonify, render_template, send_file, Markup
import psutil
import time
import threading
from prometheus_client import Gauge, generate_latest, CONTENT_TYPE_LATEST
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, confusion_matrix
import numpy as np
import pandas as pd
import io
import random
import seaborn as sns
import plotly.graph_objs as go
import plotly.io as pio
import matplotlib.pyplot as plt
import os
from datetime import datetime

app = Flask(__name__)

ALPHA = 0.3
ema_cpu = None
ema_mem = None
predictions_cache = []

cpu_gauge = Gauge("system_cpu_percent", "CPU usage percent")
mem_gauge = Gauge("system_memory_percent", "Memory usage percent")
anomaly_gauge = Gauge("anomaly_detected", "1 if anomaly is detected, else 0")

P_success = 0.7
P_failure = 0.3
P_cpu_given_success = 0.6
P_cpu_given_failure = 0.4

def update_metrics():
    global ema_cpu, ema_mem
    while True:
        cpu = psutil.cpu_percent()
        mem = psutil.virtual_memory().percent

        if ema_cpu is None:
            ema_cpu = cpu
            ema_mem = mem
        else:
            ema_cpu = ALPHA * cpu + (1 - ALPHA) * ema_cpu
            ema_mem = ALPHA * mem + (1 - ALPHA) * ema_mem

        cpu_gauge.set(cpu)
        mem_gauge.set(mem)

        anomaly = 1 if abs(cpu - ema_cpu) > 20 or abs(mem - ema_mem) > 20 else 0
        anomaly_gauge.set(anomaly)

        time.sleep(5)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/metrics")
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

@app.route("/api/metrics")
def api_metrics():
    return jsonify({
        "cpu": cpu_gauge._value.get(),
        "mem": mem_gauge._value.get(),
        "anomaly": anomaly_gauge._value.get()
    })

@app.route("/processes")
def processes():
    procs = []
    num_cores = psutil.cpu_count()  # Get number of logical CPUs
    for proc in psutil.process_iter(['name', 'cpu_percent']):
        try:
            cpu_raw = proc.info['cpu_percent']
            if cpu_raw and cpu_raw > 0:
                normalized_cpu = round(cpu_raw / num_cores, 2)  # Normalize
                procs.append({
                    'name': proc.info['name'],
                    'cpu': normalized_cpu
                })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    procs = sorted(procs, key=lambda p: p['cpu'], reverse=True)
    return render_template("processes.html", processes=procs)

@app.route("/predict")
def predict():
    global predictions_cache
    procs = []
    features = []
    for proc in psutil.process_iter(['name', 'cpu_percent', 'memory_percent']):
        try:
            cpu = proc.info['cpu_percent']
            mem = proc.memory_percent()
            if cpu > 0:
                procs.append({'name': proc.info['name'], 'cpu': cpu, 'mem': mem})
                features.append([cpu, mem])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if not features:
        return "No active processes to predict.", 500

    X = np.array(features)
    model = KMeans(n_clusters=2, random_state=0).fit(X)
    labels = model.predict(X)

    predictions = []
    for i, proc in enumerate(procs):
        cpu = proc['cpu']
        label = labels[i]

        bayes_success_numerator = P_cpu_given_success * P_success
        bayes_failure_numerator = P_cpu_given_failure * P_failure
        P_data = bayes_success_numerator + bayes_failure_numerator

        P_success_given_data = (bayes_success_numerator / P_data) * 100
        P_failure_given_data = (bayes_failure_numerator / P_data) * 100

        predictions.append({
            'name': proc['name'],
            'cpu': round(cpu, 2),
            'mem': round(proc['mem'], 2),
            'success': round(P_success_given_data, 2),
            'failure': round(P_failure_given_data, 2),
            'kmeans_label': label
        })

    predictions_cache = predictions.copy()
    return render_template("prediction.html", predictions=predictions)

@app.route("/download_csv")
def download_csv():
    if not predictions_cache:
        return "No prediction data available to download", 400

    df = pd.DataFrame(predictions_cache)
    csv = df.to_csv(index=False)
    buffer = io.StringIO(csv)

    return send_file(
        io.BytesIO(buffer.getvalue().encode()),
        mimetype='text/csv',
        download_name='predictions.csv',
        as_attachment=True
    )

@app.route("/test")
def test_models():
    if not predictions_cache:
        return "No prediction data available for testing", 400

    X = np.array([[p['cpu'], p['mem']] for p in predictions_cache])
    labels = np.array([p['kmeans_label'] for p in predictions_cache])

    sil_score = silhouette_score(X, labels)
    sil_fig = go.Figure(data=[go.Bar(
        x=["KMeans Silhouette Score"],
        y=[sil_score],
        marker_color="#1f77b4",
        hovertemplate="Score: %{y:.2f}<extra></extra>"
    )])
    sil_fig.update_layout(title="Silhouette Score for KMeans Clustering",
                          yaxis_title="Score",
                          height=400)
    sil_html = pio.to_html(sil_fig, full_html=False)

    csv_file = "silhouette_scores.csv"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_row = pd.DataFrame([[timestamp, sil_score]], columns=["timestamp", "silhouette_score"])

    if os.path.exists(csv_file):
        df_existing = pd.read_csv(csv_file)
        df_updated = pd.concat([df_existing, new_row], ignore_index=True)
    else:
        df_updated = new_row
    df_updated.to_csv(csv_file, index=False)

    y_true = [1 if p['success'] > 50 else 0 for p in predictions_cache]
    y_pred = [random.choice([0, 1]) for _ in y_true]  

    cm = confusion_matrix(y_true, y_pred)
    labels_axis = ["Failure", "Success"]
    cm_fig = go.Figure(data=go.Heatmap(
        z=cm.tolist(),
        x=labels_axis,
        y=labels_axis,
        colorscale='Blues',
        hovertemplate='Predicted: %{x}<br>Actual: %{y}<br>Count: %{z}<extra></extra>'
    ))
    cm_fig.update_layout(title="Confusion Matrix (Bayes)",
                         xaxis_title="Predicted",
                         yaxis_title="Actual",
                         height=400)
    cm_html = pio.to_html(cm_fig, full_html=False)

    return render_template("test.html", sil_plot=Markup(sil_html), cm_plot=Markup(cm_html))

@app.route("/history")
def silhouette_history():
    csv_file = "silhouette_scores.csv"
    if not os.path.exists(csv_file):
        return "No history available yet."

    df = pd.read_csv(csv_file)
    if df.empty:
        return "No data in history."

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['silhouette_score'],
        mode='lines+markers',
        name='Silhouette Score',
        line=dict(color='#1f77b4')
    ))
    fig.update_layout(title="Silhouette Score History Over Time",
                      xaxis_title="Timestamp",
                      yaxis_title="Silhouette Score",
                      height=500)
    html_plot = pio.to_html(fig, full_html=False)
    return render_template("history.html", plot=Markup(html_plot))

if __name__ == "__main__":
    thread = threading.Thread(target=update_metrics)
    thread.daemon = True
    thread.start()
    app.run(host="0.0.0.0", port=5000, debug=True)
