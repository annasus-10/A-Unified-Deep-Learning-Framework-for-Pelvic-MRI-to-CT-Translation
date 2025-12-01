import base64
import io
import numpy as np
from dash import Dash, dcc, html, Input, Output, State, callback, no_update
from PIL import Image
import cv2
import torch

from model import CBAM_UNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_fp16_models():
    print("Loading Float16 models...")

    try:
        torch.serialization.add_safe_globals([CBAM_UNet])

        model_side = torch.load(
            "models/best_model_CBAM_side_new_loss_fp16.pth",
            map_location=device,
            weights_only=False
        )
        model_top = torch.load(
            "models/best_model_CBAM_top_new_loss_fp16.pth",
            map_location=device,
            weights_only=False
        )
        model_front = torch.load(
            "models/best_model_CBAM_front_new_loss_fp16.pth",
            map_location=device,
            weights_only=False
        )

        model_side.eval()
        model_top.eval()
        model_front.eval()

        return model_side, model_top, model_front

    except Exception as e:
        print(f"Error loading models: {e}")
        return None, None, None

model_side, model_top, model_front = load_fp16_models()


def preprocess_image(img):
    input_arr = np.array(img.convert("L"))
    temp_input = (input_arr / 255.0) * 2 - 1
    temp_input = cv2.resize(temp_input, (256, 256))
    temp_input = np.expand_dims(temp_input, axis=-1)
    tensor = torch.from_numpy(temp_input).permute(2, 0, 1).float().to(device).half()
    return tensor.unsqueeze(0)


def postprocess_output(preds):
    result = np.squeeze(preds.cpu().numpy())
    final_result = ((result + 1) / 2 * 255).astype(np.uint8)
    return Image.fromarray(final_result)


def predict_side_view(img):
    print("Running SIDE view model...")
    tensor = preprocess_image(img)
    with torch.no_grad():
        preds = model_side(tensor)
    return postprocess_output(preds)


def predict_top_view(img):
    print("Running TOP view model...")
    tensor = preprocess_image(img)
    with torch.no_grad():
        preds = model_top(tensor)
    return postprocess_output(preds)


def predict_front_view(img):
    print("Running FRONT view model...")
    tensor = preprocess_image(img)
    with torch.no_grad():
        preds = model_front(tensor)
    return postprocess_output(preds)


def run_router(input_image, view_type):
    if view_type == "side":
        return predict_side_view(input_image)
    elif view_type == "top":
        return predict_top_view(input_image)
    elif view_type == "front":
        return predict_front_view(input_image)
    else:
        return input_image


def parse_image(contents):
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    return Image.open(io.BytesIO(decoded))


def pil_to_b64(image):
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{img_str}"


app = Dash(__name__)

app.layout = html.Div([
    html.H1("Multi-View AI Analysis", style={'textAlign': 'center'}),
    
    html.Div([
        html.Label("Select View:"),
        dcc.RadioItems(
            id='view-selector',
            options=[
                {'label': ' Front View Model', 'value': 'front'},
                {'label': ' Side View Model', 'value': 'side'},
                {'label': ' Top View Model', 'value': 'top'},
            ],
            value='front',
            inline=True
        ),

        html.Label("Upload Image:"),
        dcc.Upload(
            id='upload-image',
            children=html.Div(['Drag & Drop or ', html.A('Select Image')]),
            style={
                'width': '100%', 'height': '60px', 'lineHeight': '60px',
                'borderWidth': '1px', 'borderStyle': 'dashed',
                'textAlign': 'center'
            },
            multiple=False
        ),
    ], style={'maxWidth': '600px', 'margin': 'auto'}),

    html.Div([
        html.Div([
            html.H4("Input"),
            html.Img(id='original-image', style={'maxWidth': '100%', 'maxHeight': '400px'})
        ], style={'width': '45%', 'display': 'inline-block'}),

        html.Div([
            html.H4(id='output-title', children="Output"),
            html.Img(id='processed-image', style={'maxWidth': '100%', 'maxHeight': '400px'})
        ], style={'width': '45%', 'display': 'inline-block'})
    
    ], style={'margin': '20px', 'textAlign': 'center'}),
])


@callback(
    Output('original-image', 'src'),
    Output('processed-image', 'src'),
    Output('output-title', 'children'),
    Input('upload-image', 'contents'),
    Input('view-selector', 'value')
)
def update_output(contents, view_type):
    if contents is None:
        return no_update, no_update, "Output"

    input_img = parse_image(contents)
    output_img = run_router(input_img, view_type)
    output_b64 = pil_to_b64(output_img)

    return contents, output_b64, f"Prediction ({view_type.capitalize()} Model)"


if __name__ == '__main__':
    app.run(debug=True, host="0.0.0.0", port=80, use_reloader=False)
