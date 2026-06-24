import torch
import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        # Using ResNet-34 for a lighter model
        resnet = models.resnet18(pretrained=True)
        for param in resnet.parameters():
            param.requires_grad_(False)
        
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        self.embed = nn.Linear(resnet.fc.in_features, embed_size)

    def forward(self, images):
        features = self.resnet(images)
        features = features.view(features.size(0), -1)
        features = self.embed(features)
        return features

class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        """Initialize the layers of the decoder."""
        super().__init__()

        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_layers = num_layers

        self.embed = nn.Embedding(vocab_size, embed_size)

        self.lstm = nn.LSTM(embed_size,
                            hidden_size,
                            num_layers,
                            batch_first=True)

        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        """Decode image feature vectors and generate vocabulary scores."""

        embeddings = self.embed(captions[:, :-1])

        features = features.unsqueeze(1)

        inputs = torch.cat((features, embeddings), dim=1)

        lstm_out, hidden = self.lstm(inputs)

        outputs = self.fc(lstm_out)

        return outputs
    def sample(self, inputs, states=None, max_len=20):
        """Generate captions for given image features using greedy search."""
    
        output = []
        end_idx = 1  # normalmente <end> = 1 en este proyecto

        for i in range(max_len):
            hiddens, states = self.lstm(inputs, states)

            outputs = self.fc(hiddens.squeeze(1))

            # Seleccionar la palabra más probable
            _, predicted = outputs.max(1)

            predicted_id = predicted.item()
            output.append(predicted_id)

            # Parar si aparece <end>
            if predicted_id == end_idx:
                break

            # Convertir palabra a embedding para el siguiente paso
            inputs = self.embed(predicted)
            inputs = inputs.unsqueeze(1)

        return output
    
    