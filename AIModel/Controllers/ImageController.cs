
using AIModel.Services;
using Microsoft.AspNetCore.Mvc;

namespace AIModel.Controllers
{
    public class ImageController : Controller
    {
        private readonly BackgroundRemovalService _service;

        public ImageController(
            BackgroundRemovalService service)
        {
            _service = service;
        }

        [HttpGet]
        public IActionResult Index()
        {
            return View();
        }

        [HttpPost]
        [RequestSizeLimit(10 * 1024 * 1024)]
        public IActionResult Generate(IFormFile file)
        {
            if (file == null || file.Length == 0)
                return BadRequest("Please upload an image.");

            if (file.Length > 10 * 1024 * 1024)
                return BadRequest("Maximum file size is 10 MB.");

            try
            {
                using var input = file.OpenReadStream();
                using var output = new MemoryStream();

                _service.CreatePassportPhoto(input, output);

                return File(
                    output.ToArray(),
                    "image/jpeg",
                    "passport-photo.jpg"
                );
            }
            catch (Exception ex)
            {
                return BadRequest(
                    "Image processing failed: " + ex.Message);
            }
        }
    }
}
