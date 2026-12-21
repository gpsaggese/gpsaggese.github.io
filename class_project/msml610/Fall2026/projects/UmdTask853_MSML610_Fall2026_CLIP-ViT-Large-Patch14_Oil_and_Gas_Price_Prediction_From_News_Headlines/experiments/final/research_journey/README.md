# Archived research progression

The CSVs in metrics/ are exact aggregate results recovered from the named research archive, except finbert_stl_console.csv, which is transcribed from the supplied rounded console table. inventory.json records each source member and SHA-256 hash. These are **not** fresh training results. The evidence spans several different experimental blocks, so compare models inside each block only.

Run demo/GeoEnergy_Research_Journey.ipynb to reproduce the displays and figures offline, using the original results/v64 archive already supplied through the V6.4 recording update. The V10 comparison uses results/v64/matched_archives.csv. The V10 core experiment did not include optional FinBERT variants; do not claim that joint FinBERT/CrudeBERT was evaluated in that run.

The final report and main demonstration are based on V6.4 GDELT CLIP and frozen V9 numerical predictions. Scripts for that implementation are in ../v64. The original API tutorial and bounded training example remain intact; the API now contains an extra archive-level research bridge. Subsequent exploratory source-expansion checks are outside the final V6.4 protocol and did not establish consistent improvement.
