from django.urls import path
from . import views

urlpatterns = [
    path('', views.HomeView.as_view(), name='home'),
    path('persons/', views.PersonListView.as_view(), name='person_list'),
    path('persons/add/', views.PersonCreateView.as_view(), name='person_add'),
    path('persons/delete/<int:pk>/', views.PersonDeleteView.as_view(), name='person_delete'),
    path('api/recognize/', views.FaceRecognitionView.as_view(), name='face_recognition_api'),
]

