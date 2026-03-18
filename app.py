import sys
import os
import streamlit as st
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import predict_intrusion

st.title(" Network Intrusion Detection System")

protocol = st.selectbox("Protocol", ["tcp", "udp", "icmp"])
service = st.selectbox("Service", ["http", "ftp", "smtp"])
flag = st.selectbox("Flag", ["SF", "REJ", "S0"])

duration = st.number_input("Duration", min_value=0)
src_bytes = st.number_input("Source Bytes", min_value=0)
dst_bytes = st.number_input("Destination Bytes", min_value=0)

if st.button("Predict"):
    data = [protocol, service, flag, duration, src_bytes, dst_bytes]
    result = predict_intrusion(data)
    st.success(result)