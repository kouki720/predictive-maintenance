Data Card — Predictive Maintenance Dataset
Document status: Initial version — some provenance details remain to be verified against the original acquisition metadata.
Project: Predictive Maintenance
Last documented update: 2026-12-17

1. Dataset overview
This project uses time-series sensor measurements to study predictive maintenance. The data contains measurements from industrial equipment and a target/status field, machine_status, used to describe the machine's operating condition.

The objective is to prepare traceable data for analysis and, subsequently, the development and evaluation of predictive-maintenance models.
2. Data provenance and source
- Original input file: sensor.csv
- Acquisition method: handled by the project's data-ingestion pipeline.
- Original publisher / dataset URL: To be confirmed from the acquisition script and source metadata.
- License and usage conditions: To be confirmed from the original dataset's license.
- Collection equipment and acquisition protocol: Not yet documented in the project information available for this version.
Do not treat simulated records as measurements collected directly from the original equipment.
3. Dataset composition
The selected dataset is documented as containing:
- 1 timestamp column: timestamp
- 20 sensor measurement columns
- 1 target/status column: machine_status
- 22 columns in total
The 20 sensor variables are grouped by type as follows:
Sensor type	Number of variables
Temperature	9
Vibration	3
Flow	2
Pressure	2
Speed	1
Current	1
Power	1
Level	1
Total	20
The exact sensor names and units should be taken from sensor_metadata.json; units are not inferred here.
4. Target variable
machine_status represents the machine operating status. The project has encountered the following labels:
- NORMAL
- RECOVERING
- BROKEN
The class distribution must always be reported with the dataset version and processing stage, because transformations and simulation can change the number of records in each class.
5. Dataset versions and processing lineage
The pipeline maintains distinct artifacts. They must not be treated as interchangeable.
Artifact	Role
datasets/raw/extracted/sensor.csv	Original acquired input
datasets/raw/extracted/sensor_selected.csv	Selected sensor columns; reference dataset for quality analysis
datasets/raw/extracted/sensor_simulation.csv	Output produced by the simulator workflow
datasets/raw/extracted/sensor_temporal.csv	Temporal dataset managed by the pipeline
datasets/quality/sensor_quality.csv	Quality-enriched version derived from the selected original dataset
datasets/metadata/sensor_metadata.json	Sensor metadata
datasets/metadata/sensor_statistics.json	Dataset statistics, when generated
datasets/reports/	Validation and pipeline reports
The quality dataset is derived from sensor_selected.csv, not from the simulator output. This distinction is important when interpreting quality indicators and evaluating generated data.
6. Documented dataset statistics
The following figures are recorded from project runs and are not universal properties of every artifact:
Selected original dataset
- sensor_selected.csv: 220,320 rows and 22 columns.
- sensor_quality.csv: 220,320 rows, with the original 22 columns plus 24 quality-related columns.
- The quality-building run recorded 30,810 missing values in the selected source data.
- The quality-building run reported no infinite values.
Simulated / temporal dataset
A documented temporal run contained:
- 261,729 rows and 22 columns.
- Time coverage from 2026-04-01 00:00 to 2026-11-29 18:10.
- A deliberately retained temporal gap from 2026-08-31 23:59 to 2026-11-01 00:02.
- Status counts in that run: NORMAL 247,245; RECOVERING 14,477; BROKEN 7.
These temporal statistics describe that specific simulator/pipeline run. They must not be attributed to the original acquired dataset.
7. Data quality
Quality checks in the project include:
- Schema and data-type validation.
- Missing-value analysis.
- Duplicate-key checks where a timestamp/key definition applies.
- Infinite-value checks.
- Temporal continuity and gap detection.
- Status-label distribution.
- Sensor metadata and lineage generation.
For the documented temporal run, the largest missing-value counts included:
Sensor	Missing values
motor_casing_vibration	10,208
pump_discharge_pressure_2	15,383
These counts are specific to that run. Consult the latest validation outputs and statistics JSON before reporting current quality metrics.
8. Data preparation
The documented workflow includes:
1. Acquiring the original dataset.
2. Selecting the sensor variables required by the project.
3. Running the simulator workflow to produce simulated records.
4. Managing temporal data.
5. Generating sensor metadata and statistics.
6. Validating the dataset and producing reports.
7. Building quality indicators from the selected original dataset.
The authoritative implementation is defined by dvc.yaml, its stage scripts, and config/params.yaml.
9. Intended use
The dataset is intended for:
- Exploratory data analysis.
- Sensor-data quality assessment.
- Time-series analysis.
- Research and experimentation on predictive-maintenance methods.
- Model development and evaluation, once labels, splits, and evaluation protocols have been validated.
10. Out-of-scope and cautions
- This dataset card does not certify that the data is suitable for safety-critical or real-time industrial decisions.
- machine_status labels and their meaning should be validated against the original source documentation.
- Class imbalance may affect model training and evaluation.
- Missing values and temporal gaps must be handled explicitly; they should not be silently interpreted as normal operation.
- Simulated records must be identified and evaluated separately from original observations.
- No claim is made here about sensor units, sampling frequency, equipment identity, collection site, or licensing until verified from source documentation.
11. Privacy and sensitive information
No personal data is documented as part of the sensor dataset in this version. This statement should be rechecked against the complete source files and metadata before external publication.
12. Versioning and maintenance
Update this Data Card whenever the source dataset, selection logic, simulation method, quality process, or target definition changes.

For each published revision, record:
- Data Card version.
- Date of update.
- Source dataset version or checksum.
- Relevant DVC revision / Git commit.
- Dataset artifact and pipeline stage to which reported statistics refer.
13. Open items to complete
- [ ] Confirm the original dataset publisher, URL, and license.
- [ ] Confirm the meaning and origin of machine_status.
- [ ] Document sensor units and exact names from sensor_metadata.json.
- [ ] Confirm the sampling frequency and acquisition protocol.
- [ ] Regenerate statistics from the current pipeline outputs before publishing numerical metrics.
- [ ] Record the Git commit and DVC version associated with the documented artifacts.