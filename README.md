## Note
This project is implemented to practice applying several fundamental machine learning models for detecting encrypted data flows with abnormal behavior. The project is currently being improved to enhance performance through richer datasets, more efficient feature processing, and experiments with deep learning and unsupervised models.

`abnormal-detect-pcap` is a tool developed to analyze and predict abnormal traffic patterns from .pcap files

## Result
- SVM
![](resource/svm.PNG)
- OC-SVM
![](resource/oc-svm.PNG)
- Autoencoder
![](resource/autoencoder.PNG)

## Feature
- [x] The script extracts a best-effort set of flow features. If your trained models expect a different feature set or ordering, provide `feature_list.json`.
- [ ] FastAPI service and WebUI for upload and analyze pcap file.
- [ ] Integ to SIEM tool to analysis in realtime, create log and trigger alert.

## Use example

Command
```
python abnormal-detect-pcap.py --pcap examples/sample.pcap --models models/ --out demo_results.cs

- examples/sample.pcap — your input PCAP file (one or more flows).
- models/ — directory containing the trained artifacts (preprocess_pipeline.joblib, - svm_model.joblib, ocsvm_model.joblib, optional autoencoder.h5 and ae_threshold.npy, optional feature_list.json).
- demo_results.csv — produced output.
```

Output

![](resource/output-example.PNG)


## Future improvement

...