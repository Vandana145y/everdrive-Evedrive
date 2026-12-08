\# Production Architecture – Before It Breaks



\## 1. Architecture Diagram



```text

&#x20;      400,000 Vehicles

&#x20;              |

&#x20;              v

&#x20;    Sensor Data Collection

&#x20;              |

&#x20;              v

&#x20;      Secure Data Ingestion

&#x20;              |

&#x20;              v

&#x20;     Retry / Offline Buffer

&#x20;              |

&#x20;              v

&#x20;      Data Validation

&#x20;              |

&#x20;              v

&#x20;      Data Cleaning

&#x20;              |

&#x20;              v

&#x20;    Seven-Day Feature Creation

&#x20;              |

&#x20;              v

&#x20;      Approved ML Model

&#x20;              |

&#x20;              v

&#x20;   Breakdown Probability Scores

&#x20;              |

&#x20;              v

&#x20;      Service Optimization

&#x20;              |

&#x20;              v

&#x20;     Daily Service List

&#x20;              |

&#x20;              v

&#x20;      Output Storage

&#x20;              |

&#x20;              v

&#x20;    Monitoring and Alerts

```



\## 2. Production Design



\### Data Ingestion



Collect sensor information from all vehicles every night. Use persistent buffering so temporary mobile network failures do not result in lost data.



\### Handling Patchy Mobile Networks



\- Store sensor events locally when a connection is unavailable.

\- Retry transmission when connectivity returns.

\- Use unique event IDs to avoid duplicate records.

\- Track delayed and missing data.

\- Process late-arriving events safely.



\### Data Processing



Validate incoming records, handle missing and invalid sensor values, and generate rolling seven-day features.



\### Model Prediction



Load the approved Random Forest model and generate next-day breakdown probabilities for all eligible vehicles.



\### Service Selection



Calculate expected savings and select vehicles within the daily servicing capacity.



\### Monitoring



Monitor pipeline failures, processing duration, missing data, data drift, Brier score, and model calibration.



\## 3. Scaling to 400,000 Vehicles



The current project is a working prototype using the supplied dataset. For production, processing should be benchmarked with 400,000 vehicles.



Possible improvements include:



\- Vectorized feature engineering.

\- Batch prediction.

\- Parallel processing.

\- Efficient storage and indexing.

\- Separating ingestion, prediction, and service selection.

\- Automated retry and alert mechanisms.



\## 4. Failure Recovery



If a nightly run fails:



1\. Record the error and notify the operations team.

2\. Retry temporary failures.

3\. Preserve the previous successful output.

4\. Do not publish partial results.

5\. Resume from the last completed processing stage when safe.



\## 5. Deployment



The pipeline can run as a scheduled nightly Python job on a company-managed server. The current prototype uses free, open-source Python libraries and does not require a paid cloud service.

