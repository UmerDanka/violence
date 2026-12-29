# Dataset provenance

The allowed origins, Git revisions, expected class counts and inventory hashes are in [q1/sources.json](../q1/sources.json). Only releases with a verified acquisition route are enabled. There is no mirror fallback. Check applicable use and redistribution conditions with each provider.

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
| UBI-Fights | [University project](https://socia-lab.di.ubi.pt/EventDetection/) and [direct ZIP supplied by Bruno Degardin](https://github.com/DegardinBruno/human-self-learning-anomaly/issues/21) | The university host failed to respond. The author provides an HTTP URL. Verify the archive independently with the authors before admission. Reserve for headless zero-shot evaluation. |
| Hockey Fight | [VISILAB project](https://visilab.etsii.uclm.es/?page_id=1397) and [original project path cited in Fast Fight Detection](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0120448) | The lab's historical project directory and HockeyFights.zip both returned HTTP 404. |

### Retrying original sources

Run `python -m q1 stage vid hockey ubi` for a fresh attempt. Select individual identifiers to limit disk use. The command requests original university archives and public Dataverse v2.0 archive files. It may use tens of gigabytes if all sources come online. Check [Dataverse service status](https://support.dataverse.harvard.edu/status) if the API redirects. No scheduled retries or account credentials are used.

Each attempt writes a local receipt under `data/incoming/<dataset>/`. Downloads stay isolated from the audit. A ZIP integrity check and a locally computed SHA-256 cannot authenticate an HTTP download. Before enabling a new source, confirm the release, access terms, counts, file checksums, annotations and source-group rules. RWF-2000 remains disabled pending a current author-approved route.

No raw material from existing local folders is eligible. Keep dataset files out of Git, even when an upstream source hosts its own files publicly.
