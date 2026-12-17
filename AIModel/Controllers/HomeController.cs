using AIModel.Models;
using AIModel.Services;
using Microsoft.AspNetCore.Mvc;
using System.Diagnostics;

namespace AIModel.Controllers
{
    public class HomeController : Controller
    {
        private readonly BackgroundRemovalService _service;

        public HomeController(BackgroundRemovalService service)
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
        public IActionResult Remove(IFormFile file)
        {
            if (file == null || file.Length == 0)
                return BadRequest("Please upload an image.");

            if (file.Length > 10 * 1024 * 1024)
                return BadRequest("Maximum file size is 10 MB.");

            try
            {
                using var input = file.OpenReadStream();
                using var output = new MemoryStream();

                _service.RemoveBackground(input, output);

                return File(
                    output.ToArray(),
                    "image/png",
                    "background-removed.png"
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
