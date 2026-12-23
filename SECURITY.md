# Security

Please report a vulnerability privately through
[GitHub's security advisories](https://github.com/PardeshiSourabh/facadeseg-rt/security/advisories/new),
not in a public issue. You can expect a first answer within a week.

Only the latest release receives fixes.

- The tool runs on your machine. It sends no telemetry, and images never leave the computer.
- Its only network access is downloading the model and, for training, the datasets. Every file is checked
  against a SHA-256 hash stored in the code, and refused if it differs. `--offline` turns downloads off.
- Image and video files are decoded by Pillow and OpenCV. Keep both up to date if you process files from
  people you do not know.
