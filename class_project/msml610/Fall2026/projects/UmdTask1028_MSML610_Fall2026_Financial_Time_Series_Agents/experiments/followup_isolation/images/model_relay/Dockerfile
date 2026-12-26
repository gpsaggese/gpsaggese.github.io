# Relay of the follow-up (experiments/followup_isolation/plan.json): TCP port
# 11436 only, to the record-only proxy of the host; no other destination.
FROM fin_ts_agents_bench:0.1.0
COPY fin_ts_agents_model_relay.py /opt/relay/fin_ts_agents_model_relay.py
CMD ["python3", "/opt/relay/fin_ts_agents_model_relay.py"]
