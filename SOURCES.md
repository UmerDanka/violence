# Dataset provenance

The allowed origins, Git revisions, expected class counts and inventory hashes are in [q1/sources.json](q1/sources.json). Only releases with a verified acquisition route are enabled. There is no mirror fallback. The registry is an acquisition record. Check applicable use and redistribution conditions with each provider.

## Enabled releases

| Dataset | Author source | Import rule |
| --- | --- | --- |
| AIRTLab | [Lab repository](https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos/tree/1f7747e104301ccaa82ef5a2f6804b51ced1c398) | Use both cameras. Pair matching filename stems within the same class. The numeric sequence restarts per class. |
| Bus Violence | [Authors’ project](https://ciampluca.github.io/bus_violence_dataset/) and [Zenodo record 7044203](https://zenodo.org/records/7044203) | Use the published train and test lists. The release contains no verified camera-to-event key. Respect the noncommercial condition on the project page and in the deposit description. |
| SCFD | [Author repository](https://github.com/seymanurakti/fight-detection-surv-dataset/tree/ff83b7c521e5ca4eb67a212cc42dbc54f39d6290) | Parse the authors’ videos.txt. Preserve both entries for nofi022 and both source ranges covering nofi076. This conservatively joins the implicated groups. |
| VioPeru | [Paper](https://www.mdpi.com/1424-8220/24/2/668) and [author repository](https://github.com/hhuillcen/VioPeru/tree/cbd84b77469455fde4c796b2bac0f98e3d46c3a3) | Select train and val only. Keep the separate false-positive validation directory out of the 280-clip benchmark. Preserve the original val label. No event IDs are inferred from city suffixes. |

For GitHub releases, the importer checks the selected commit's tree, archive names and Git blob identities of imported files. For Bus, it checks Zenodo's published MD5 and a locally pinned SHA-256. Each complete inventory has its own SHA-256 over canonical JSON rows containing relative paths, per-file SHA-256, labels, source groups and official split. Archive SHA-256 values are calculated locally. These local hashes are distinct from publisher-signed attestations. A changed release requires a fresh provenance review.

## Unresolved releases

| Dataset | Primary reference | Reason acquisition remains disabled |
| --- | --- | --- |
| RWF-2000 | [Authors’ repository](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection) | The maintainers cite privacy restrictions. A third-party deposit crediting the paper's authors is insufficient evidence of an authorized release. |
| VID | [Data paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11951989/) and [Harvard Dataverse](https://doi.org/10.7910/DVN/N4LNZD) | The paper describes 3,020 clips. The [DOI metadata](https://api.datacite.org/dois/10.7910/DVN/N4LNZD) describes 3,000. Resolve the release version, raw subset, file checksums and terms before ingestion. |
| UBI-Fights | [University project](https://socia-lab.di.ubi.pt/EventDetection/) | No verified local download from the university host. Reserve for headless zero-shot evaluation. No training, previews or manual image gallery. |
| Hockey Fight | [VISILAB project](https://visilab.etsii.uclm.es/?page_id=1397) | An author project page was identified. A working original archive has yet to be verified. |

No raw material from existing local folders is eligible. Keep dataset files out of Git, even when an upstream source hosts its own files publicly.
