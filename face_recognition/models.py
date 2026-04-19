from django.db import models
from django.urls import reverse

# Create your models here.
class Person(models.Model):
    name = models.CharField(max_length=100)
    photo = models.ImageField(upload_to='faces/')
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return self.name
    
    def get_absolute_url(self):
        return reverse('person_detail', args=[str(self.id)])
