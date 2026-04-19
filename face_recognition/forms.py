from django import forms
from .models import Person

class PersonForm(forms.ModelForm):
    class Meta:
        model = Person
        fields = ['name', 'photo']
        widgets = {
            'name': forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'Enter name'}),
            'photo': forms.FileInput(attrs={'class': 'form-control'})
        }

class FaceRecognitionForm(forms.Form):
    photo = forms.ImageField(
        widget=forms.FileInput(attrs={'class': 'form-control'})
    )

