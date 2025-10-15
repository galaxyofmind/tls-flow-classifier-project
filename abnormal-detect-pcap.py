#!/usr/bin/env python3
"""
abnormal-detect-pcap.py

Analyze a .pcap file using trained models (SVM, OC-SVM, Autoencoder) and produce a per-flow malware detection report.

Usage:
    python abnormal-detect-pcap.py --pcap sample.pcap --models models/ --out results.csv

Expectations / required files in --models directory:
  - preprocess_pipeline.joblib       (contains {'imputer':..., 'scaler':...})
  - svm_model.joblib                 (supervised SVM trained earlier)
  - ocsvm_model.joblib               (one-class SVM)
  - autoencoder.h5                   (Keras autoencoder model) [optional]
  - ae_threshold.npy                 (single float threshold for AE) [optional]
  - feature_list.json                (ordered list of feature names used during training) [recommended]

Limitations / notes:
- The feature extraction here is a best-effort set of per-flow features (durations, packet counts, sizes, simple TLS handshake indicators like SNI present, TLS version if available, cipher count).
- For best results, provide the original feature ordering used during training via feature_list.json. If missing, the script will use a default feature set (which may not match your trained models) and you should expect shape mismatches.
- If autoencoder threshold (ae_threshold.npy) is not provided, the script will compute a threshold from the current pcap's benign-like flows (best-effort). This is suboptimal; save the threshold derived from your training runs instead.

"""

import argparse
import os
import json
import math
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import joblib
import pyshark
import datetime
import warnings

# TensorFlow/keras may not be required if AE not used
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
except Exception:
    tf = None
    load_model = None


# ------------------ Feature extraction per flow ------------------
# We'll aggregate packets into flows by 5-tuple (src, dst, sport, dport, protocol)
# We'll compute a set of numeric features commonly useful for encrypted-traffic analysis.

DEFAULT_FEATURE_LIST = [
    'duration',
    'total_packets',
    'total_bytes',
    'mean_pkt_len',
    'std_pkt_len',
    'min_pkt_len',
    'max_pkt_len',
    'packets_from_src',
    'packets_from_dst',
    'bytes_from_src',
    'bytes_from_dst',
    'avg_iat',
    'std_iat',
    'num_tls_packets',
    'num_tls_handshakes',
    'sni_present',
    'tls_version_major',
    'cipher_count',
    'handshake_bytes',
    'ratio_handshake_bytes'
]


def flow_key_from_packet(pkt):
    """
    Return a normalized flow key (tuple) for a packet or None if not TCP/IP.
    Key normalized so that src/dst are in packet direction order (we keep original src->dst orientation)
    """
    try:
        # ip layer
        if hasattr(pkt, 'ip'):
            ip_src = pkt.ip.src
            ip_dst = pkt.ip.dst
        elif hasattr(pkt, 'ipv6'):
            ip_src = pkt.ipv6.src
            ip_dst = pkt.ipv6.dst
        else:
            return None
        # tcp
        if hasattr(pkt, 'tcp'):
            sport = pkt.tcp.srcport
            dport = pkt.tcp.dstport
            proto = 'TCP'
        elif hasattr(pkt, 'udp'):
            sport = pkt.udp.srcport
            dport = pkt.udp.dstport
            proto = 'UDP'
        else:
            return None
        return (ip_src, ip_dst, int(sport), int(dport), proto)
    except Exception:
        return None


def extract_tls_info_from_packet(pkt):
    """
    Attempt to extract simple TLS/client-hello info from packet using pyshark fields.
    Returns dict with keys: is_tls, is_handshake, handshake_type (if available), sni_present (bool), tls_version, cipher_count, handshake_bytes
    """
    info = {
        'is_tls': False,
        'is_handshake': False,
        'handshake_type': None,
        'sni_present': 0,
        'tls_version': None,
        'cipher_count': 0,
        'handshake_bytes': 0,
    }
    try:
        # pyshark layer names may be 'tls' or 'ssl' depending on tshark
        tls_layer = None
        for layer in pkt.layers:
            lname = layer.layer_name.lower()
            if lname in ('tls', 'ssl'):
                tls_layer = layer
                break
        if tls_layer is None:
            return info
        info['is_tls'] = True
        # handshake type: try to read handshake type field if present
        # common pyshark fields: tls.handshake.type, ssl.handshake.type
        # we can check all fields on layer
        fields = {f.field_name: f.show for f in tls_layer.field_lines}
        # note: field_lines contains tuples (field_name, show) in some pyshark versions; handle gracefully
        # We'll fallback to attribute style access
        try:
            # sni
            sni = None
            if hasattr(tls_layer, 'handshake_extensions_server_name'):
                sni = str(getattr(tls_layer, 'handshake_extensions_server_name'))
            elif hasattr(tls_layer, 'extensions_server_name'):
                sni = str(getattr(tls_layer, 'extensions_server_name'))
            if sni and sni != '':
                info['sni_present'] = 1
        except Exception:
            pass
        # handshake type (1=client_hello, 2=server_hello etc.)
        try:
            if hasattr(tls_layer, 'handshake_type'):
                ht = str(getattr(tls_layer, 'handshake_type'))
                info['handshake_type'] = ht
                info['is_handshake'] = True
        except Exception:
            pass
        # TLS version
        try:
            if hasattr(tls_layer, 'record_version'):
                info['tls_version'] = str(getattr(tls_layer, 'record_version'))
            elif hasattr(tls_layer, 'handshake_version'):
                info['tls_version'] = str(getattr(tls_layer, 'handshake_version'))
        except Exception:
            pass
        # cipher count: try a few typical attributes
        try:
            # sometimes single attribute 'handshake_ciphersuites' or 'handshake_ciphersuite'
            if hasattr(tls_layer, 'handshake_ciphersuites'):
                cc = getattr(tls_layer, 'handshake_ciphersuites')
                # show may be comma separated
                info['cipher_count'] = len(str(cc).split(','))
            elif hasattr(tls_layer, 'handshake_ciphersuite'):
                info['cipher_count'] = 1
        except Exception:
            pass
        # handshake bytes: if the TLS layer records length
        try:
            if hasattr(tls_layer, 'length'):
                info['handshake_bytes'] = int(getattr(tls_layer, 'length'))
            elif hasattr(pkt, 'length'):
                info['handshake_bytes'] = int(getattr(pkt, 'length'))
        except Exception:
            pass
    except Exception:
        pass
    return info


def extract_flows_from_pcap(pcap_path, max_packets=None, display_progress=False):
    """
    Parse pcap and aggregate packets into flows. Returns a dict mapping flow_key->list of packet records.
    Packet record: dict {ts, length, src, dst, srcport, dstport, direction (True if from src->dst), tls_info}
    """
    flows = defaultdict(list)
    cap = pyshark.FileCapture(pcap_path, keep_packets=False)
    total = 0
    try:
        for pkt in cap:
            total += 1
            if max_packets and total > max_packets:
                break
            if display_progress and total % 1000 == 0:
                print(f"Processed {total} packets...")
            try:
                key = flow_key_from_packet(pkt)
                if key is None:
                    continue
                # sniff_time as timestamp
                try:
                    ts = float(pkt.sniff_timestamp)
                except Exception:
                    ts = None
                # length
                plen = None
                try:
                    plen = int(pkt.length)
                except Exception:
                    try:
                        plen = int(pkt.frame_info.len)
                    except Exception:
                        plen = 0
                # direction: compare pkt.ip.src with key[0]
                try:
                    if hasattr(pkt, 'ip'):
                        pkt_src = pkt.ip.src
                    elif hasattr(pkt, 'ipv6'):
                        pkt_src = pkt.ipv6.src
                    else:
                        pkt_src = None
                except Exception:
                    pkt_src = None
                direction = (pkt_src == key[0])
                tls_info = extract_tls_info_from_packet(pkt)
                rec = {
                    'ts': ts,
                    'len': plen,
                    'src': key[0],
                    'dst': key[1],
                    'sport': key[2],
                    'dport': key[3],
                    'proto': key[4],
                    'direction': 1 if direction else 0,
                    'tls': tls_info,
                }
                flows[key].append(rec)
            except Exception:
                # skip problematic packet
                continue
    finally:
        cap.close()
    return flows


def compute_flow_features(flows):
    """Compute feature vector for each flow.
    Returns pandas.DataFrame rows with flow metadata and features.
    """
    rows = []
    for key, pkts in flows.items():
        if len(pkts) == 0:
            continue
        # sort by timestamp if available
        pkts_sorted = sorted(pkts, key=lambda x: x['ts'] if x['ts'] is not None else 0)
        ts_list = [p['ts'] for p in pkts_sorted if p['ts'] is not None]
        lengths = [p['len'] for p in pkts_sorted]
        duration = 0.0
        if len(ts_list) >= 2:
            duration = ts_list[-1] - ts_list[0]
        total_packets = len(lengths)
        total_bytes = int(sum(lengths))
        mean_pkt_len = float(np.mean(lengths)) if lengths else 0.0
        std_pkt_len = float(np.std(lengths)) if lengths else 0.0
        min_pkt_len = int(min(lengths)) if lengths else 0
        max_pkt_len = int(max(lengths)) if lengths else 0
        packets_from_src = sum(1 for p in pkts_sorted if p['direction'] == 1)
        packets_from_dst = total_packets - packets_from_src
        bytes_from_src = sum(p['len'] for p in pkts_sorted if p['direction'] == 1)
        bytes_from_dst = total_bytes - bytes_from_src
        # inter-arrival times
        iats = []
        for i in range(1, len(ts_list)):
            iats.append(ts_list[i] - ts_list[i - 1])
        avg_iat = float(np.mean(iats)) if iats else 0.0
        std_iat = float(np.std(iats)) if iats else 0.0
        # TLS related stats
        num_tls_packets = sum(1 for p in pkts_sorted if p['tls']['is_tls'])
        num_tls_handshakes = sum(1 for p in pkts_sorted if p['tls']['is_handshake'])
        sni_present = int(any(p['tls']['sni_present'] == 1 for p in pkts_sorted))
        # tls version: take majority if present
        tls_versions = [p['tls']['tls_version'] for p in pkts_sorted if p['tls']['tls_version']]
        tls_version_major = None
        if tls_versions:
            try:
                # extract numeric-like parts
                cnt = Counter(tls_versions)
                tls_version_major = cnt.most_common(1)[0][0]
            except Exception:
                tls_version_major = None
        # cipher count: max observed
        cipher_counts = [p['tls']['cipher_count'] for p in pkts_sorted if p['tls']['cipher_count']]
        cipher_count = int(max(cipher_counts)) if cipher_counts else 0
        handshake_bytes = int(sum(p['tls']['handshake_bytes'] for p in pkts_sorted))
        ratio_handshake_bytes = float(handshake_bytes) / float(total_bytes) if total_bytes > 0 else 0.0

        row = {
            'flow_src': key[0],
            'flow_dst': key[1],
            'flow_sport': key[2],
            'flow_dport': key[3],
            'protocol': key[4],
            'duration': duration,
            'total_packets': total_packets,
            'total_bytes': total_bytes,
            'mean_pkt_len': mean_pkt_len,
            'std_pkt_len': std_pkt_len,
            'min_pkt_len': min_pkt_len,
            'max_pkt_len': max_pkt_len,
            'packets_from_src': packets_from_src,
            'packets_from_dst': packets_from_dst,
            'bytes_from_src': bytes_from_src,
            'bytes_from_dst': bytes_from_dst,
            'avg_iat': avg_iat,
            'std_iat': std_iat,
            'num_tls_packets': num_tls_packets,
            'num_tls_handshakes': num_tls_handshakes,
            'sni_present': sni_present,
            'tls_version_major': tls_version_major if tls_version_major is not None else '',
            'cipher_count': cipher_count,
            'handshake_bytes': handshake_bytes,
            'ratio_handshake_bytes': ratio_handshake_bytes,
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


# ------------------ Prediction / orchestration ------------------


def load_models(models_dir):
    models = {}
    # preprocess
    pp_path = os.path.join(models_dir, 'preprocess_pipeline.joblib')
    if os.path.exists(pp_path):
        models['preprocess'] = joblib.load(pp_path)
    else:
        models['preprocess'] = None
    # svm
    svm_path = os.path.join(models_dir, 'svm_model.joblib')
    if os.path.exists(svm_path):
        models['svm'] = joblib.load(svm_path)
    else:
        models['svm'] = None
    # ocsvm
    oc_path = os.path.join(models_dir, 'ocsvm_model.joblib')
    if os.path.exists(oc_path):
        models['ocsvm'] = joblib.load(oc_path)
    else:
        models['ocsvm'] = None
    # autoencoder
    ae_path = os.path.join(models_dir, 'autoencoder.h5')
    if os.path.exists(ae_path) and load_model is not None:
        models['ae'] = load_model(ae_path)
    else:
        models['ae'] = None
    # ae threshold
    ae_th_path = os.path.join(models_dir, 'ae_threshold.npy')
    if os.path.exists(ae_th_path):
        models['ae_threshold'] = float(np.load(ae_th_path))
    else:
        models['ae_threshold'] = None
    # feature list
    fl_path = os.path.join(models_dir, 'feature_list.json')
    if os.path.exists(fl_path):
        with open(fl_path, 'r') as f:
            models['feature_list'] = json.load(f)
    else:
        models['feature_list'] = DEFAULT_FEATURE_LIST
    return models


def align_features(df, feature_list):
    """Ensure df has columns in order of feature_list. Fill missing with NaN.
    Returns numpy array X ready for preprocessing.
    """
    X_df = pd.DataFrame()
    for feat in feature_list:
        if feat in df.columns:
            X_df[feat] = df[feat]
        else:
            # missing -> create NaN column
            X_df[feat] = np.nan
    return X_df


def predict_on_flows(df_features, models, verbose=False):
    results = df_features.copy()
    preprocess = models.get('preprocess')
    feature_list = models.get('feature_list')
    X_df = align_features(df_features, feature_list)
    # Preprocess
    if preprocess is not None:
        imputer = preprocess.get('imputer')
        scaler = preprocess.get('scaler')
        if imputer is not None and scaler is not None:
            X_imp = imputer.transform(X_df.values)
            X_scaled = scaler.transform(X_imp)
        else:
            X_scaled = X_df.values.astype(float)
    else:
        X_scaled = X_df.values.astype(float)

    # SVM
    svm = models.get('svm')
    if svm is not None:
        try:
            pred_svm = svm.predict(X_scaled)
            results['pred_svm'] = pred_svm.astype(int)
        except Exception as e:
            warnings.warn(f"SVM prediction failed: {e}")
            results['pred_svm'] = -1
    else:
        results['pred_svm'] = -1

    # OC-SVM
    ocsvm = models.get('ocsvm')
    if ocsvm is not None:
        try:
            raw = ocsvm.predict(X_scaled)  # +1 inlier, -1 outlier
            pred_oc = np.where(raw == -1, 1, 0)
            results['pred_ocsvm'] = pred_oc.astype(int)
        except Exception as e:
            warnings.warn(f"OC-SVM prediction failed: {e}")
            results['pred_ocsvm'] = -1
    else:
        results['pred_ocsvm'] = -1

    # Autoencoder
    ae = models.get('ae')
    if ae is not None:
        try:
            recon = ae.predict(X_scaled)
            mse = np.mean(np.square(recon - X_scaled), axis=1)
            results['ae_mse'] = mse
            ae_th = models.get('ae_threshold')
            if ae_th is None:
                # fallback: set threshold = mean + 3*std of current mse (NOTE: may be contaminated)
                ae_th = float(np.mean(mse) + 3 * np.std(mse))
                warnings.warn("Autoencoder threshold not provided; computed fallback threshold from this pcap's MSE values (may be suboptimal).")
            results['ae_threshold'] = ae_th
            results['pred_ae'] = (mse > ae_th).astype(int)
        except Exception as e:
            warnings.warn(f"Autoencoder prediction failed: {e}")
            results['ae_mse'] = -1
            results['pred_ae'] = -1
    else:
        results['ae_mse'] = -1
        results['pred_ae'] = -1

    return results


# ------------------ Main CLI ------------------


def main():
    parser = argparse.ArgumentParser(description="Analyze pcap and detect malware flows using trained models")
    parser.add_argument('--pcap', required=True, help='Input pcap file')
    parser.add_argument('--models', required=True, help='Directory containing trained models and preprocess pipeline')
    parser.add_argument('--out', default='detection_results.csv', help='Output CSV with results')
    parser.add_argument('--max-packets', type=int, default=None, help='Max packets to process (for testing)')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    pcap_path = args.pcap
    models_dir = args.models
    out_csv = args.out

    if not os.path.exists(pcap_path):
        print(f"PCAP not found: {pcap_path}")
        return
    if not os.path.isdir(models_dir):
        print(f"Models dir not found: {models_dir}")
        return

    print("Loading models from:", models_dir)
    models = load_models(models_dir)
    print("Parsing pcap and extracting flows (this may take a while)...")
    flows = extract_flows_from_pcap(pcap_path, max_packets=args.max_packets, display_progress=args.verbose)
    print(f"Extracted {len(flows)} flows from pcap")

    if len(flows) == 0:
        print("No flows found. Exiting.")
        return

    print("Computing flow-level features...")
    df_features = compute_flow_features(flows)
    print(f"Computed features for {len(df_features)} flows")

    print("Running predictions...")
    results = predict_on_flows(df_features, models, verbose=args.verbose)

    # Save results
    # include flow identifying columns and predictions
    cols_to_save = ['flow_src', 'flow_dst', 'flow_sport', 'flow_dport', 'protocol'] + models.get('feature_list', DEFAULT_FEATURE_LIST) + ['pred_svm', 'pred_ocsvm', 'pred_ae', 'ae_mse', 'ae_threshold']
    # keep only columns that exist
    cols_to_save = [c for c in cols_to_save if c in results.columns]
    results.to_csv(out_csv, index=False)
    print(f"Saved results to {out_csv}")

    # Print short summary
    def show_count(col):
        if col in results.columns:
            cnt = Counter(results[col])
            print(f"{col} counts: {dict(cnt)}")

    show_count('pred_svm')
    show_count('pred_ocsvm')
    show_count('pred_ae')

    print("Done.")


if __name__ == '__main__':
    main()
