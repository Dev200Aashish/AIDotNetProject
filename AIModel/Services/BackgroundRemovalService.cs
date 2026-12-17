using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.Formats.Jpeg;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;

namespace AIModel.Services
{
    public class BackgroundRemovalService : IDisposable
    {
        private const int ModelSize = 320;

        // 35 x 45 mm at 300 DPI
        private const int OutputWidth = 413;
        private const int OutputHeight = 531;

        private const double TargetAspect = (double)OutputWidth / OutputHeight;

        // Passport framing: head height as a fraction of the final photo
        // and the free space above the top of the head.
        private const double HeadFraction = 0.66;
        private const double TopMarginFraction = 0.08;

        // Light blue background
        private static readonly Rgb24 BackgroundColor = new Rgb24(173, 216, 230);

        private readonly InferenceSession _session;
        private readonly string _inputName;
        private readonly ILogger<BackgroundRemovalService> _logger;

        public BackgroundRemovalService(
            IWebHostEnvironment env,
            ILogger<BackgroundRemovalService> logger)
        {
            string modelPath = Path.Combine(
                env.ContentRootPath,
                "Model",
                "u2netp.onnx");

            if (!File.Exists(modelPath))
                throw new FileNotFoundException(
                    "U2NetP model not found", modelPath);

            _session = new InferenceSession(modelPath);
            _inputName = _session.InputMetadata.Keys.First();
            _logger = logger;
        }

        public void CreatePassportPhoto(Stream input, Stream output)
        {
            using var original = Image.Load<Rgb24>(input);

            // Respect the EXIF orientation of phone photos.
            original.Mutate(x => x.AutoOrient());

            int width = original.Width;
            int height = original.Height;

            // 1. Build the saliency mask.
            using var maskImage = CreateMask(original);

            // The mask is produced on a square (stretched) image. Resize it
            // back to the photo's real proportions before measuring the
            // person, otherwise head/body ratios are distorted.
            int maskHeight = Math.Max(1, (int)Math.Round(
                (double)ModelSize * height / width));

            using var proportionalMask = maskImage.Clone(
                x => x.Resize(ModelSize, maskHeight));

            // 2. Find the main person (largest connected region).
            var person = FindMainPerson(proportionalMask);
            if (person is null)
                throw new InvalidOperationException(
                    "Person could not be detected in the image.");

            // 3. Work out where the head is.
            var head = LocateHead(person);

            // 4. Turn the head measurements into a passport crop.
            Rectangle crop = ComputeCrop(head, person, width, height);

            _logger.LogInformation(
                "Passport: image={Width}x{Height} mask={MaskWidth}x{MaskHeight} " +
                "person={Top}..{Bottom} headWidth={HeadWidth:F1} " +
                "headHeight={HeadHeight:F1} headTop={HeadTop} " +
                "centreX={CentreX:F1} crop={Crop}",
                width, height, person.Width, person.Height,
                person.Top, person.Bottom, head.Width, head.Height,
                head.Top, head.CentreX, crop);

            // 5. Crop the photo, then scale it to the passport size.
            using var cropped = original.Clone(x => x.Crop(crop));

            using var photo = cropped.Clone(
                x => x.Resize(OutputWidth, OutputHeight));

            // 6. Run the model on the crop as well. The mask then matches the
            //    final framing instead of stretching the 320 px full-photo
            //    mask over the face, which keeps the cut-out edges sharp.
            using var cropMask = CreateMask(cropped);

            var cropPerson = FindMainPerson(cropMask);

            if (cropPerson != null)
                KeepMainComponent(cropMask, cropPerson);

            using var maskPhoto = cropMask.Clone(
                x => x.Resize(OutputWidth, OutputHeight));

            using var result = new Image<Rgb24>(OutputWidth, OutputHeight);

            for (int y = 0; y < OutputHeight; y++)
            {
                for (int x = 0; x < OutputWidth; x++)
                {
                    Rgb24 foreground = photo[x, y];

                    float alpha = maskPhoto[x, y].PackedValue / 255f;

                    byte r = (byte)Math.Clamp(
                        foreground.R * alpha +
                        BackgroundColor.R * (1 - alpha), 0, 255);

                    byte g = (byte)Math.Clamp(
                        foreground.G * alpha +
                        BackgroundColor.G * (1 - alpha), 0, 255);

                    byte b = (byte)Math.Clamp(
                        foreground.B * alpha +
                        BackgroundColor.B * (1 - alpha), 0, 255);

                    result[x, y] = new Rgb24(r, g, b);
                }
            }

            // 7. Save as JPEG without carrying over camera metadata.
            result.Metadata.ExifProfile = null;
            result.Metadata.IptcProfile = null;
            result.Metadata.XmpProfile = null;

            result.Save(output, new JpegEncoder { Quality = 92 });
        }

        /// <summary>
        /// Runs U2NetP and returns the saliency mask at 320 x 320.
        /// </summary>
        private Image<L8> CreateMask(Image<Rgb24> original)
        {
            using var resized = original.Clone(
                x => x.Resize(ModelSize, ModelSize));

            var tensor = new DenseTensor<float>(
                new[] { 1, 3, ModelSize, ModelSize });

            for (int y = 0; y < ModelSize; y++)
            {
                for (int x = 0; x < ModelSize; x++)
                {
                    Rgb24 pixel = resized[x, y];

                    float r = pixel.R / 255f;
                    float g = pixel.G / 255f;
                    float b = pixel.B / 255f;

                    tensor[0, 0, y, x] = (r - 0.485f) / 0.229f;
                    tensor[0, 1, y, x] = (g - 0.456f) / 0.224f;
                    tensor[0, 2, y, x] = (b - 0.406f) / 0.225f;
                }
            }

            using var results = _session.Run(new[]
            {
                NamedOnnxValue.CreateFromTensor(_inputName, tensor)
            });

            var prediction = results.First().AsTensor<float>();

            float min = float.MaxValue;
            float max = float.MinValue;

            for (int y = 0; y < ModelSize; y++)
            {
                for (int x = 0; x < ModelSize; x++)
                {
                    float value = prediction[0, 0, y, x];

                    min = Math.Min(min, value);
                    max = Math.Max(max, value);
                }
            }

            var mask = new Image<L8>(ModelSize, ModelSize);

            float range = max - min;

            for (int y = 0; y < ModelSize; y++)
            {
                for (int x = 0; x < ModelSize; x++)
                {
                    float value = prediction[0, 0, y, x];

                    float normalized = range > 0
                        ? (value - min) / range
                        : 0;

                    mask[x, y] = new L8((byte)Math.Clamp(
                        normalized * 255f, 0f, 255f));
                }
            }

            return mask;
        }

        /// <summary>
        /// Labels connected regions of the mask and returns the largest one
        /// together with its per-row profile.
        /// </summary>
        private static PersonRegion? FindMainPerson(Image<L8> mask)
        {
            int width = mask.Width;
            int height = mask.Height;

            var values = new byte[width, height];

            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    values[x, y] = mask[x, y].PackedValue;
                }
            }

            var labels = new int[width, height];
            var areas = new List<int> { 0 };

            var stack = new Stack<(int X, int Y)>();

            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    if (values[x, y] <= 128 || labels[x, y] != 0)
                        continue;

                    int label = areas.Count;
                    int area = 0;

                    stack.Push((x, y));
                    labels[x, y] = label;

                    while (stack.Count > 0)
                    {
                        var (cx, cy) = stack.Pop();
                        area++;

                        for (int dy = -1; dy <= 1; dy++)
                        {
                            for (int dx = -1; dx <= 1; dx++)
                            {
                                int nx = cx + dx;
                                int ny = cy + dy;

                                if (nx < 0 || ny < 0 ||
                                    nx >= width || ny >= height)
                                    continue;

                                if (labels[nx, ny] != 0 ||
                                    values[nx, ny] <= 128)
                                    continue;

                                labels[nx, ny] = label;
                                stack.Push((nx, ny));
                            }
                        }
                    }

                    areas.Add(area);
                }
            }

            if (areas.Count <= 1)
                return null;

            int mainLabel = 1;

            for (int i = 2; i < areas.Count; i++)
            {
                if (areas[i] > areas[mainLabel])
                    mainLabel = i;
            }

            // Reject tiny blobs (blank walls, logos, sensor noise) that the
            // model occasionally marks as salient. A real person always
            // covers more than one percent of the frame.
            if (areas[mainLabel] < width * height / 100.0)
                return null;

            var count = new int[height];

            int top = -1;
            int bottom = -1;

            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    if (labels[x, y] != mainLabel)
                        continue;

                    count[y]++;
                }

                if (count[y] >= 2)
                {
                    if (top < 0)
                        top = y;

                    bottom = y;
                }
            }

            if (top < 0 || bottom <= top)
                return null;

            return new PersonRegion
            {
                Label = mainLabel,
                Labels = labels,
                Count = count,
                Top = top,
                Bottom = bottom,
                Width = width,
                Height = height
            };
        }

        /// <summary>
        /// Estimates the height and horizontal centre of the head so the
        /// final crop is framed on the face instead of the whole body.
        /// </summary>
        private static HeadLocation LocateHead(PersonRegion person)
        {
            int top = person.Top;
            int personHeight = person.Bottom - person.Top + 1;

            // Smoothed row widths.
            var smooth = new double[person.Height];

            for (int y = 0; y < person.Height; y++)
            {
                double sum = 0;
                int n = 0;

                for (int k = -2; k <= 2; k++)
                {
                    int yy = y + k;

                    if (yy < 0 || yy >= person.Height)
                        continue;

                    sum += person.Count[yy];
                    n++;
                }

                smooth[y] = sum / n;
            }

            // Width of the head measured just below the crown.
            int crownEnd = Math.Min(
                person.Bottom,
                top + Math.Max(6, (int)Math.Round(0.10 * personHeight)));

            double crownWidth = 4;

            for (int y = top; y <= crownEnd; y++)
                crownWidth = Math.Max(crownWidth, smooth[y]);

            double headHeight;
            double headWidth = crownWidth;

            double neckHeight = FindNeckHeadHeight(
                person, smooth, top, personHeight, crownWidth,
                out double peakWidth);

            // The widest row scanned may already be the shoulders, so only
            // trust the peak when it is still head-sized. The final cap
            // guarantees the crop can never wrap the whole body, which was
            // the original framing bug.
            headWidth = Math.Max(
                crownWidth,
                Math.Min(peakWidth, 1.6 * crownWidth));

            headWidth = Math.Min(headWidth, 0.6 * personHeight);

            if (neckHeight > 0)
                headHeight = neckHeight;
            else
                headHeight = 1.4 * headWidth;

            headHeight = Math.Clamp(
                headHeight,
                0.8 * headWidth,
                Math.Min(personHeight, Math.Max(0.9 * headWidth, 0.6 * personHeight)));

            // Horizontal centre of the head: average x of the upper part of
            // the head region (avoids shoulders skewing the centre).
            int centreEnd = Math.Min(
                person.Bottom,
                top + Math.Max(1, (int)Math.Round(0.7 * headHeight)));

            double sumX = 0;
            long pixels = 0;

            for (int y = top; y <= centreEnd; y++)
            {
                for (int x = 0; x < person.Width; x++)
                {
                    if (person.Labels[x, y] != person.Label)
                        continue;

                    sumX += x;
                    pixels++;
                }
            }

            double centreX = pixels > 0
                ? sumX / pixels
                : person.Width / 2.0;

            return new HeadLocation
            {
                Top = top,
                Height = headHeight,
                Width = headWidth,
                CentreX = centreX
            };
        }

        /// <summary>
        /// Finds the chin/neck by locating the narrow point between the head
        /// and the shoulders. Returns -1 when no reliable neck is visible.
        /// </summary>
        private static double FindNeckHeadHeight(
            PersonRegion person,
            double[] smooth,
            int top,
            int personHeight,
            double crownWidth,
            out double peakWidth)
        {
            peakWidth = crownWidth;

            int searchStart = top + Math.Max(4, (int)Math.Round(0.08 * personHeight));
            int searchEnd = Math.Min(
                person.Bottom,
                top + Math.Max(8, (int)Math.Round(0.55 * personHeight)));

            // First local maximum (widest part of the head).
            int peakY = -1;
            double peak = crownWidth;

            for (int y = searchStart; y <= searchEnd - 2; y++)
            {
                double before = smooth[Math.Max(top, y - 2)];
                double after = smooth[Math.Min(person.Bottom, y + 2)];

                peak = Math.Max(peak, smooth[y]);

                if (smooth[y] >= before && smooth[y] > after && smooth[y] > 4)
                {
                    peakY = y;
                    break;
                }
            }

            peakWidth = peak;

            if (peakY < 0)
                return -1;

            // The neck is the narrowest point after the head peak, before
            // the silhouette widens into the shoulders.
            int end = Math.Min(
                person.Bottom,
                peakY + Math.Max(8, (int)Math.Round(0.45 * personHeight)));

            int neckY = -1;
            double neckMin = double.MaxValue;

            for (int y = peakY + 1; y <= end; y++)
            {
                if (smooth[y] < neckMin)
                {
                    neckMin = smooth[y];
                    neckY = y;
                }

                if (smooth[y] > peak * 1.5)
                    break;
            }

            if (neckY < 0)
                return -1;

            double headHeight = neckY - top;

            // Reject implausible results (head height should be a bit more
            // than the head width) so we fall back to the body estimate.
            if (headHeight < peak * 1.05 || headHeight > peak * 2.0)
                return -1;

            return headHeight;
        }

        private static Rectangle ComputeCrop(
            HeadLocation head,
            PersonRegion person,
            int width,
            int height)
        {
            double scale = (double)width / person.Width;

            double headHeight = head.Height * scale;
            double headCentreX = head.CentreX * scale;
            double headTop = head.Top * scale;

            double cropHeight = headHeight / HeadFraction;
            double cropWidth = cropHeight * TargetAspect;

            if (cropWidth > width)
            {
                cropWidth = width;
                cropHeight = cropWidth / TargetAspect;
            }

            if (cropHeight > height)
            {
                cropHeight = height;
                cropWidth = cropHeight * TargetAspect;
            }

            double left = headCentreX - cropWidth / 2.0;
            double top = headTop - TopMarginFraction * cropHeight;

            left = Math.Clamp(left, 0, width - cropWidth);
            top = Math.Clamp(top, 0, height - cropHeight);

            int x0 = Math.Max(0, (int)Math.Round(left));
            int y0 = Math.Max(0, (int)Math.Round(top));
            int w = Math.Min(width - x0, Math.Max(1, (int)Math.Round(cropWidth)));
            int h = Math.Min(height - y0, Math.Max(1, (int)Math.Round(cropHeight)));

            return new Rectangle(x0, y0, w, h);
        }

        private static void KeepMainComponent(
            Image<L8> mask,
            PersonRegion person)
        {
            var labels = person.Labels;

            for (int y = 0; y < mask.Height; y++)
            {
                for (int x = 0; x < mask.Width; x++)
                {
                    if (labels[x, y] == person.Label)
                        continue;

                    mask[x, y] = new L8(0);
                }
            }
        }

        /// <summary>
        /// Removes the background from the uploaded photo and returns it as a
        /// transparent PNG at the original framing and resolution.
        /// </summary>
        public void RemoveBackground(Stream input, Stream output)
        {
            using var original = Image.Load<Rgba32>(input);

            original.Mutate(x => x.AutoOrient());

            int width = original.Width;
            int height = original.Height;

            using var rgb = original.CloneAs<Rgb24>();
            using var mask = CreateMask(rgb);

            using var sized = mask.Clone(x => x.Resize(width, height));

            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    Rgba32 pixel = original[x, y];

                    original[x, y] = new Rgba32(
                        pixel.R,
                        pixel.G,
                        pixel.B,
                        sized[x, y].PackedValue);
                }
            }

            original.Metadata.ExifProfile = null;
            original.Metadata.IptcProfile = null;
            original.Metadata.XmpProfile = null;

            original.SaveAsPng(output);
        }

        public void Dispose()
        {
            _session.Dispose();
        }

        private sealed class PersonRegion
        {
            public int Label { get; init; }
            public int[,] Labels { get; init; } = new int[0, 0];
            public int[] Count { get; init; } = Array.Empty<int>();
            public int Top { get; init; }
            public int Bottom { get; init; }
            public int Width { get; init; }
            public int Height { get; init; }
        }

        private sealed class HeadLocation
        {
            public int Top { get; init; }
            public double Height { get; init; }
            public double Width { get; init; }
            public double CentreX { get; init; }
        }
    }
}
