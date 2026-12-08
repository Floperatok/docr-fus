# DOCR-FUS
A fast computer vision tool (OCR) for your everyday Dofus life.

## Installation


Clone:
```
git clone 
```

Download the dependencies
```
uv sync
```

## Usage
For now, only items and coefficients detection on the crushing menu is implemented. Activate it with the `--crushing` flag.

Run on an existing screenshot:
``` 
uv run docr-fus --crushing /path/to/your/image.png
```

Or by taking a full screenshot:
```
uv run docr-fus --crushing
```

You also can install the application to use it anywhere (like for scripting):
```
uv tool install .
```
