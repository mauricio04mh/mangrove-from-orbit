# Spectral indices computed from surface reflectance (0 to 1). 
# Band names follow Earth Search: blue, green, red, nir, swir16, swir22.
#
#   NDVI  = (NIR - Red) / (NIR + Red)                      vegetation vigour
#   MNDWI = (Green - SWIR1) / (Green + SWIR1)              open water
#   MVI   = (NIR - Green) / (SWIR1 - Green)                mangrove (Baloloy et al., 2020)
#   CMRI  = NDVI - NDWI, with NDWI = (Green - NIR) / (Green + NIR)
#   NDMI  = (NIR - SWIR1) / (NIR + SWIR1)                  canopy moisture
#   EVI   = 2.5 (NIR - Red) / (NIR + 6 Red - 7.5 Blue + 1)
#   SAVI  = 1.5 (NIR - Red) / (NIR + Red + 0.5)
#   GCI   = NIR / Green - 1                                chlorophyll
#   NBR   = (NIR - SWIR2) / (NIR + SWIR2)                  damage, loss of moisture
#   SIPI  = (NIR - Blue) / (NIR - Red)                     pigments
#   ARVI  = (NIR - (2 Red - Blue)) / (NIR + (2 Red - Blue))
