# Group prototype - how to add your part

One app for the whole group: `streamlit run app/streamlit_app.py` (from the Implementation folder).
It reads `group/members.yaml` and, for every enabled member, shows their images, their
segmentation (mask + transparent outline over the original) and lets you overlay several
members' results on the same original image.

To add yourself:
1. `group/<id>/images/` - your original images (`<image_id>.png`, 8-bit grey - no HU).
   Optional `manifest.csv` with columns `image_id, split` (train/test) to mark your 10 test images.
2. `group/<id>/ground_truth/<image_id>_<organ>.png` - ground-truth masks (optional, enables Dice/IoU).
3. Either a live plugin `group/<id>/plugin.py` (copy `group/_template/plugin.py`), or
   pre-computed result masks `group/<id>/masks/<image_id>_<organ>.png`.
   Only a plugin can run on uploaded images and on other members' images.
4. Optional: `group/<id>/results/` with your CSV tables, figures (`fig/*.png`) and Excel file.
5. Set `enabled: true` (and your label / organ) in `group/members.yaml`.

Each member must use different images from the dataset (member 1 uses LiTS cases 0-7).
