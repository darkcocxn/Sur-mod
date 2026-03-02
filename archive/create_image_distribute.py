from openai import OpenAI
from datetime import datetime
import os
import requests
import base64

client = OpenAI(
  base_url="https://api.bianxie.ai/v1",
  api_key="sk-eMtMzsohv9YIraWnztvWAzoa0erRfz9GcYinikoBvZ1fNs9I",
)

def create_one_image(prompt, size="1792x1024", quality="medium", filename=None):
  # Generate only image
  response = client.images.generate(
      model="gpt-image-2",
      prompt=prompt,
      size=size,
      quality=quality,
      n=1
  )

  if hasattr(response.data[0], 'b64_json'):
    image_data = base64.b64decode(response.data[0].b64_json)
  elif hasattr(response.data[0], 'url'):
    image_url = response.data[0].url
    image_response = requests.get(image_url)
    image_data = image_response.content
  else:
    raise ValueError("Unsupported response format")

  timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  filename = f"generated_image_{timestamp}.png"

  with open(filename, "wb") as f:
      f.write(image_data)

if __name__ == "__main__":
    create_one_image(prompt="生成一张小猫的图片，用卡通形象标识")