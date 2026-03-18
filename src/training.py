import os
import logging
import tensorflow as tf
import keras_tuner as kt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Dropout,GlobalAveragePooling2D,BatchNormalization
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping,ReduceLROnPlateau

Model_Directory = "model_file"
Logging_Directory = "log_file"

os.makedirs(Model_Directory,exist_ok=True)
os.makedirs(Model_Directory,exist_ok=True)

logging.basicConfig(
    filename = os.path.join(Logging_Directory,"brain_tumor_detection.log"),
    level = logging.INFO,
    format = '%(asctime)s - %(levelname)s - %(message)s',
    filemode = 'a'

)
# Datagenerator For Getting The Data
def image_data_generator():
  try:
      train_datagen = ImageDataGenerator(
          preprocessing_function = preprocess_input,
          shear_range = 0.2,
          rotation_range = 15,
          zoom_range = 0.1,
          horizontal_flip = True ,
          width_shift_range = 0.1,
          height_shift_range = 0.1
      )

      test_datagen = ImageDataGenerator(
          preprocessing_function = preprocess_input
      )


      train_generator = train_datagen.flow_from_directory(
          directory = "/content/Training",
          target_size = (224,224),
          batch_size = 32,
          class_mode = "categorical"
      )

      test_generator = test_datagen.flow_from_directory(
          directory = "/content/Testing",
          target_size = (224,224),
          batch_size = 32,
          class_mode = "categorical"

      )
      logging.info("Images Loaded Successfully")
      return train_generator,test_generator
  except Exception as e:
    logging.error(f'Exception are raised loading images : {e}')
    raise e

def build_model(hp):
  try:
      base_model = EfficientNetB0(
          include_top = False,
          weights = 'imagenet',
          input_shape = (224,224,3)
        )
      base_model.trainable = True

      for layer in base_model.layers[:-20]:
        layer.trainable = False

      model = Sequential()
      model.add(base_model)
      model.add(GlobalAveragePooling2D())
      layers = hp.Int('layers',min_value=1,max_value=5)
      counter = 0
      for i in range(layers):
        if i==0:
          model.add(Dense(hp.Int('units'+ str(i),min_value=32,max_value=128,step=32),
                          activation=hp.Choice('activation'+str(i),values=['relu']),
                          kernel_regularizer=l2(hp.Choice('regulizer'+str(i),values=[0.0001,0.00001,0.000001])),
                          kernel_initializer=hp.Choice('initializer'+str(i),values=['he_normal','he_uniform','glorot_uniform','glorot_normal'])))
          model.add(BatchNormalization())
          model.add(Dropout(hp.Choice('dropout'+str(i),values=[0.1,0.2,0.3])))
        else:
          model.add(Dense(hp.Int('units'+ str(i),min_value=32,max_value=128,step=32),
                          activation=hp.Choice('activation'+str(i),values=['relu']),
                          kernel_regularizer=l2(hp.Choice('regulizer'+str(i),values=[0.0001,0.00001,0.000001])),
                          kernel_initializer=hp.Choice('initializer'+str(i),values=['he_normal','he_uniform','glorot_uniform','glorot_normal'])))
          model.add(BatchNormalization())
          model.add(Dropout(hp.Choice('dropout'+str(i),values=[0.1,0.2,0.3])))

          counter+=1

      model.add(Dense(4,activation='softmax'))
      model.compile(
            optimizer=tf.keras.optimizers.Adam(
                hp.Float("learning_rate", 1e-5, 1e-3, sampling="log")
            ),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
      logging.info('Model Loading Successfully')
      logging.info('Keras Tuner Done Successfully')
      logging.info('Model Compiled Successfully')
      return model
  except Exception as e:
    logging.error(f'Exception are raised during model loading : {e}')
    raise e

def early_stopping():
  try:
      callbacks =[ EarlyStopping(
          monitor='val_loss',
          patience=3,
          verbose=1,
          mode='auto',
          start_from_epoch=0,
          restore_best_weights=True),
      ReduceLROnPlateau(
          monitor='val_loss',
          factor=0.2,
          patience=3,
          min_lr=1e-6,
          verbose=1)]
      logging.info("Early Stopping Function Created Succeessfully")
      return callbacks
  except Exception as e:
    logging.error(f"Exception are raised in the earlystopping function : {e}")
    raise e

def tuner(train_generator,test_generator,callbacks):
  try:
      kerastuner = kt.RandomSearch(
          build_model,
          objective='val_loss',
          max_trials=3,
          directory='Keras_Tuner_Directory',
          project_name = 'Brain_Tumor_Detection')

      kerastuner.search(train_generator,epochs=20,validation_data=test_generator,callbacks=callbacks)

      model = kerastuner.get_best_models(num_models=1)[0]
      logging.info("keras tuner searching done")
      return model
  except Exception as e:
    logging.error(f'Exception are raised during keras tuner searching : {e}')
    raise e

def model_fit(model,callbacks,train_generator,test_generator):
  try:
      model.fit(train_generator,epochs=20,validation_data=test_generator,callbacks=callbacks)
      model.save(os.path.join(Model_Directory,"brain_tumor_model.keras"))
      logging.info('Model Training Done')
      logging.info('Model is Saved in "brain_tumor_model.h5 file"')
  except Exception as e:
    logging.error(f'Exception are Raise During model fitting : {e}')
    raise e

def train_model():
  try:
      logging.info("==== Training Started ====")
      train_generator,test_generator = image_data_generator()
      callbacks = early_stopping()
      model = tuner(train_generator,test_generator,callbacks)
      model_fit(model,callbacks,train_generator,test_generator)
      logging.info("==== Training Completed ====")
  except Exception as e:
    logging.error(f"excetion are raised during model training : {e}")
    raise e

if __name__ == "__main__":
  try:
      train_model()
  except Exception as e:
    logging.error(f"Model Pipeline Failed : {e}")
    raise e