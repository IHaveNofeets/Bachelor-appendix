Place reference images in refImages/<dataset>/ and run with --useRef to include them in
requests for the dataset with the same name under Images/. Without --useRef, references
are not included.

Supported extensions: .png, .jpg, .jpeg, .webp, .bmp, .tif, .tiff, .gif.
Images are sent in path order. Other files are ignored.
If the matching dataset folder is missing or contains no images, the run uses no references.

Annotated examples can also be placed in nested folders. Each folder should contain a
truth.json with an "image" field naming the original image in that folder (for example,
org.png). If the folder also contains crop.png, the crop is sent instead and bounding boxes
and polygons are shifted to crop coordinates using the dataset's crop_offsets.json.
Otherwise, the image named in truth.json is sent. Standalone images without truth.json are
sent as-is.