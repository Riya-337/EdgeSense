## 1. Introduction

Oil and gas, chemical processing, water distribution, and power generation rely on centrifugal pumps for transfer, injection, and circulation. An unexpected failure of one of these pumps causes downtime, high repair costs, environmental hazards, and risk to workers. Predictive maintenance, which detects developing faults from sensor data before they cause failure, is the standard response, but its effectiveness depends on where the analysis runs.

Many industrial assets, particularly oil and gas sites, operate in remote locations with slow or unstable connectivity to centralized cloud systems. Cloud-only monitoring can therefore detect faults late or miss them altogether during network degradation, while edge-only monitoring on resource-constrained devices cannot sustain computationally intensive analysis or provide fleet-wide visibility. EdgeSense is an end-to-end cyber-physical monitoring system that combines edge and cloud intelligence. Under normal conditions it processes telemetry in the cloud, and it switches to local edge processing when network latency rises, when a critical vibration level is reached, or when the cloud is unreachable. The project supports SDG 9 by promoting resilient industrial infrastructure and AI-driven monitoring.

## 2. Problem Definition

### 2.1 Problem Statement

Cloud-dependent predictive maintenance systems may experience increased detection latency or become unavailable during network degradation and outages, delaying the identification of abnormal pump operating conditions. Edge devices can provide local monitoring and faster response, but they struggle to sustain continuous, computationally intensive anomaly detection, and static processing strategies do not account for changing network conditions, device workloads, or available computing resources. There is therefore a need for an adaptive edge-cloud framework that allocates pump anomaly detection between edge and cloud resources based on network availability and computational constraints, so that monitoring remains timely, reliable, and resilient during intermittent connectivity.

### 2.2 Background Information (Literature Review)

Prior work establishes centrifugal pumps as suitable assets for machine-learning-based condition monitoring. Sunal et al. (2022) reviewed machine-learning fault detection for centrifugal-pump induction motors, and Ahmad et al. (2022) showed that supervised contrastive learning on vibration signals can effectively diagnose pump faults. Both focus on diagnostic accuracy rather than on where computation should run. Almazrouei et al. (2023) reviewed AI-based predictive maintenance for water-injection pumps in oil and gas, and Souza et al. (2024) demonstrated a CNN-based fault detection system on a real offshore water-injection pump. These works confirm the importance of pump monitoring in the target industry but do not investigate adaptive computation between edge and cloud.

Work on distributed architectures addresses the placement question more directly. Ramzey et al. (2023) integrated industrial IoT and edge computing for real-time crude-oil monitoring and showed the limitations of centralized SCADA approaches. Francisco et al. (2023) reviewed cloud and edge computing for oil and gas digital twins, Bala et al. (2024) discussed the latency and resource limits that motivate moving maintenance intelligence to the edge, and Sathupadi et al. (2024) proposed a hybrid edge-cloud predictive maintenance framework with dynamic workload management. Kapoor et al. (2025) reviewed 1,281 IIoT publications and identified communication reliability, scalability, and resource efficiency as open challenges, while Cheng et al. (2026) demonstrated collaborative edge-cloud anomaly detection for industrial compressors over 5G. The gap across this literature is a pump-specific, adaptive edge-cloud approach that is evaluated under degraded network connectivity, which is the gap EdgeSense addresses.

## 3. Objectives

### 3.1 Primary Objectives

Design and develop an ML-based anomaly detection system for centrifugal pumps using vibration and motor-current measurements to identify abnormal operating conditions.

Establish a resilient edge-cloud architecture that enables continuous local monitoring and alert generation despite intermittent connectivity between remote equipment and cloud infrastructure.

Develop an adaptive processing strategy that considers network conditions, anomaly severity, and computational resource availability to determine where data should be processed.

Investigate the performance trade-offs between cloud-only, edge-only, and adaptive edge-cloud approaches in terms of detection accuracy, response time, communication overhead, and resource utilization.

### 3.2 Secondary Objectives

Reduce dependence on uninterrupted cloud connectivity and optimize sensor-data transmission in industrial monitoring.

Contribute to UN SDG 9.4 by showing how intelligent monitoring can improve equipment reliability and support the upgrade of industrial infrastructure.

Build a reproducible simulation and testing pipeline so that the results can be verified and extended to real hardware.

## 4. Methodology

Data Collection and Simulation: Obtain or generate centrifugal pump sensor data, including vibration, current and voltage measurements under normal and faulty operating conditions.

Feature Extraction: Extract relevant features such as vibration RMS, peak, kurtosis, frequency components, current imbalance and voltage imbalance to represent the pump's operating condition.

Machine Learning Model: Train a Random Forest classification model to identify whether the pump is operating normally or exhibiting anomalous behaviour.

Edge-Cloud Architecture: Deploy the ML inference service on two environments:

Edge: A local machine for low-latency, offline-capable inference.

Cloud: An Azure VM for remote inference and cloud-based processing.

Adaptive Decision Engine: Monitor cloud connectivity and latency, then dynamically decide whether incoming sensor data should be processed locally or in the cloud. Emergency conditions and poor network connectivity trigger local processing.

Network Degradation Testing: Simulate network delay, packet loss and connectivity interruptions to evaluate system resilience.

Performance Evaluation: Compare edge and cloud inference performance using latency, routing decisions, inference time and total response time. Record results as structured JSON events for analysis and dashboard integration.

Figure 1. Methodology Flowchart

## 5. Project Execution

The EdgeSense system was developed in multiple stages, integrating machine learning-based anomaly detection with a dynamic cloud-edge processing mechanism.

## 5.1 Data Generation and Signal Processing

The project uses a physics-based simulator to generate industrial pump sensor data under different operating conditions. The dataset consists of 22,500 one-second data windows representing 183 operating conditions, including both healthy and faulty pump conditions.

The sy stem processes data from 11 sensor channels, consisting of five vibration, three current, and three voltage channels, sampled at 20 kHz. Each one-second window contains 20,000 samples. Signal processing techniques are applied to extract 21 statistical, frequency-domain, and condition-related features from the sensor data.

## 5.2 Machine Learning Model Development

A Random Forest classification model was developed to identify abnormal pump operating conditions. The extracted features are used as input to the model, which predicts whether a pump is operating normally or exhibiting an anomaly.

The model was trained using 200 decision trees with balanced class weights. Its performance was evaluated using GroupKFold cross-validation, StratifiedKFold cross-validation, and a held-out test dataset to assess its ability to identify faults under both familiar and previously unseen operating conditions.

## 5.3 Cloud-Edge Integration

The machine learning model was integrated with a hybrid cloud-edge architecture. An Azure-hosted inference service handles cloud-based predictions, while a locally deployed FastAPI service provides edge-based inference.

A decision engine continuously monitors network latency and vibration levels to determine where the prediction should be performed.

If vibration peak reaches or exceeds 9.0 g, processing is immediately routed to the local edge.

If cloud latency exceeds 100 ms or the cloud service becomes unavailable, processing switches to the local edge.

Otherwise, the request is sent to the Azure cloud for prediction.

This mechanism allows the system to maintain local processing capability during network degradation or cloud service interruptions.

## 5.4 Deployment and Testing

The cloud inference service was deployed on an Azure Virtual Machine, while the edge inference service was containerized using Docker and deployed locally.

The complete system was tested using simulated sensor data and network conditions. Network delays were introduced using Linux traffic control (tc) to evaluate the routing mechanism under degraded connectivity.

The system generates JSON prediction events containing information such as extracted features, anomaly predictions, confidence scores, processing location, inference time, cloud latency, and routing decisions.

Figure 2. System Integration

## 6. Tools and Techniques

The following tools, technologies, and techniques were used in developing EdgeSense.

## 6.1 Programming Languages and Development Environment

Python: Used for dataset generation, signal processing, machine learning, and backend development.

Visual Studio Code: Used as the primary development environment for writing, debugging, and managing the project.

Linux (Ubuntu): Used for executing the application, managing services, and performing network testing.

## 6.2 Signal Processing and Feature Extraction

NumPy: Used for numerical computations and processing sensor signals.

SciPy: Used for signal processing operations, including Fast Fourier Transform (FFT).

FFT: Used to convert vibration and electrical signals into the frequency domain for identifying frequency-related patterns.

Statistical Feature Extraction: Used to calculate features such as RMS, peak value, kurtosis, skewness, and crest factor.

Frequency-Domain Analysis: Used to extract spectral characteristics, including dominant frequency, spectral centroid, and frequency-band energy.

## 6.3 Machine Learning and Model Evaluation

Scikit-learn: Used to implement and train the Random Forest classification model.

Random Forest Classifier: Used to classify pump operating conditions as healthy or anomalous.

GroupKFold and StratifiedKFold: Used for cross-validation under different evaluation settings.

Confusion Matrix: Used to evaluate correct and incorrect anomaly predictions.

Performance Metrics: Precision, recall, and F1-score were used to measure model performance.

## 6.4 Cloud and Edge Deployment

Microsoft Azure Virtual Machine: Used to host the cloud-based machine learning inference service.

FastAPI: Used to develop HTTP-based inference services for cloud and edge processing.

Docker: Used to containerize the local edge inference service.

Docker Compose: Used to manage the containerized edge deployment.

Linux Traffic Control (tc): Used to simulate network delays and test the system's ability to switch between cloud and edge processing.

JSON: Used to represent prediction events and record information about anomaly detection, inference performance, and routing decisions.

## 7. Partial Results

### 7.1. Dataset Generation and Training

The model performs well on this simulated dataset, including conditions it did not see during training. But performance is uneven: it often misses some subtle faults and can raise many false alarms when healthy data has unfamiliar noise. These results are not yet evidence of real-pump performance.

Dataset:22,500 one-second windows across 183 conditions; 76% are anomalous. The data is simulated to resemble the NLN-EMP pump dataset, not measured from a real pump.

Best reported model:21 vibration, current, and voltage features. On 5-fold validation with entire conditions held out, it achieved 97.2% F1(97.0% precision, 97.5% recall).

Held-out test:96.6% F1, with 99.5% recall. It detected 5,172 anomalous windows and missed 28, but also incorrectly flagged 341 healthy windows.

Feature comparison:Adding six features to the 15-feature baseline raised unseen-condition F1 from 96.7% to 97.2%—a small improvement on simulated data.

Main weaknesses:Recall was low for bearing grease contamination (16%) and broken rotor bar (75.7%) on unseen conditions. In a separate stress test, false alarms were 7.7% for healthy windows with in-range hum, and 86.2%with louder, out-of-range hum.

Interpretation:Strong overall results, but the headline scores hide specific fault and noise weaknesses. Validate on real pump data before relying on the model operationally.

## 7.2 Edge Cloud Setup

EdgeSense is set up as a cloud-first telemetry processing system with local fallback. The decision engine replays rows from a bundled dataset and sends each row’s feature payload to the configured cloud API during normal operation. If the cloud is unreachable or too slow, or if the emergency vibration threshold is reached, it routes that window to the local edge API instead.

For each replayed window, the engine prints a JSON event locally with the prediction result, where it was processed, the routing decision, and—when using the simulated dataset—the ground-truth label for comparison. The results are not currently saved to an Azure file or database, and the Azure API does not log the full request body.

The local edge service can be started from the provided Docker setup. The Azure service must be deployed and running separately for cloud predictions to work; the repository contains deployment instructions, but its live availability has not been verified. The bundled replay data is simulated, not live sensor telemetry.

The code implements cloud-first routing, emergency and network-based edge fallback, and local JSON output for dataset replay. Persistent cloud-side results storage and full request-body monitoring are not currently part of the system.

Fig 3. Predicted JSON logs on Edge and Cloud based on network latency to Cloud

Fig 4. API logs from Cloud, in one case prediction is on edge so /predict API is not called, but in the second case it is

## 8. Expected Outcome

Development of a functional prototype: an ML-based anomaly detector for centrifugal pumps together with an edge-cloud testbed that keeps detecting faults during cloud disconnection.

Improvement in system availability and responsiveness, measured as detection accuracy, end-to-end latency, communication overhead, and CPU and memory use under controlled network conditions.

A technical contribution in the form of an adaptive edge-cloud placement mechanism for pump monitoring, validated against fixed edge-only and cloud-only strategies.

Societal and industrial impact through more reliable industrial equipment, reduced dependence on continuous cloud connectivity, and more efficient sensor-data transmission, in line with SDG 9.4.

Scope for academic or professional contribution through a journal or conference publication, and for further research or implementation at scale on physical test benches.

## 9. Refernces

[1] C. E. Sunal, V. Dyo, and V. Velisavljevic, “Review of Machine Learning Based Fault Detection for Centrifugal Pump Induction Motors,” IEEE Access, vol. 10, pp.

71344–71355, 2022, doi: 10.1109/access.2022.3187718.

[2] S. Ahmad, Z. Ahmad, and J.-M. Kim, “A Centrifugal Pump Fault Diagnosis Framework Based on Supervised Contrastive Learning,” Sensors, vol. 22, no. 17, p.

6448, Aug. 2022, doi: 10.3390/s22176448.

[3] S. M. Almazrouei, F. Dweiri, R. Aydın, and A. Alnaqbi, “A Review on the Advancements and Challenges of Artificial Intelligence Based Models for Predictive

Maintenance of Water Injection Pumps in the Oil and Gas Industry,” SN Applied Sciences, vol. 5, no. 12, Dec. 2023, doi: 10.1007/s42452-023-05618-y.

[4] H. Ramzey, M. Badawy, M. Elhosseini, and A. A. Elbaset, “I2OT-EC: A Framework for Smart Real-Time Monitoring and Controlling Crude Oil Production Exploiting

IIOT and Edge Computing,” Energies, vol. 16, no. 4, p. 2023, Jan. 2023, doi: 10.3390/en16042023.

[5] Francisco Paiva Knebel, R. Trevisan, Santana, M. Abel, and Juliano Araújo Wickboldt, “A Study on Cloud and Edge Computing for the Implementation of Digital

Twins in the Oil & Gas Industries,” Computers & Industrial Engineering, vol. 182, pp. 109363–109363, Aug. 2023, doi: 10.1016/j.cie.2023.109363.

[6] A. Bala et al., “Artificial Intelligence and Edge Computing for Machine Maintenance-Review,” Artificial Intelligence Review, vol. 57, no. 5, Apr. 2024, doi:

10.1007/s10462-024-10748-9.

[7] A. Cláudia, B. de, and Silva, “Development of a CNN-based Fault Detection System for a Real Water Injection Centrifugal Pump,” Expert Systems with Applications,

vol. 244, pp. 122947–122947, June 2024, doi: 10.1016/j.eswa.2023.122947.

[8] Kaushik Sathupadi, Sandesh Achar, S. V. Bhaskaran, N. Faruqui, M. Abdullah-Al-Wadud, and J. Uddin, “Edge-Cloud Synergy for AI-Enhanced Sensor Network

Data: A Real-Time Predictive Maintenance Framework,” Sensors, vol. 24, no. 24, pp. 7918–7918, Dec. 2024, doi: 10.3390/s24247918.

[9] D. Kapoor, D. Gupta, and M. Uppal, “Analyzing the Impact of Edge, Fog and Cloud Computing on Predictive Maintenance in the Industrial Internet of Things,”

Discover Computing, vol. 28, no. 1, Sept. 2025, doi: 10.1007/s10791-025-09653-8.

[10] N. Cheng, L. Zhao, S. Wang, and Y. Hu, “A 5G-Enabled Edge–Cloud Collaborative Framework for Anomaly Detection in Industrial Compressor PLC Data,” Array,

vol. 30, p. 100940, July 2026, doi: 10.1016/j.array.2026.100940.
